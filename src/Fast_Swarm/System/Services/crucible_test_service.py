"""
Crucible Test Service - Run mass walk-forward validation on frozen agents.

Tests agents on every asset/candle with $50k paper money.
Scores overall fitness and per-regime (bull, bear, chop, lowvol) fitness.

NOTE: Uses the SAME fitness formula as the main backtest service.
The Crucible is just a more rigorous backtest, not a different scoring system.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.Backtest.Services.backtest_service import (
    calculate_backtest_metrics,
    calculate_metrics_by_regime,
)
from Fast_Swarm.local_agents.backtest.engine import create_backtest_engine
from Fast_Swarm.local_agents.core.state import AgentRecord

from ..Models.crucible_models import CrucibleEntry


class CrucibleTestService:
    """Service for running Crucible tests."""

    def __init__(self):
        self.starting_balance = 50000.0

    async def run_crucible_test(
        self,
        session: AsyncSession,
        entry_id: int,
        assets: list[str] | None = None,
    ) -> dict:
        """
        Run a full Crucible test for a snapshot.
        """
        # Get entry
        result = await session.exec(select(CrucibleEntry).where(CrucibleEntry.id == entry_id))
        entry = result.first()

        if not entry:
            raise ValueError(f"Crucible entry {entry_id} not found")

        if entry.status != "pending":
            return {"status": entry.status, "message": "Test already started or completed"}

        # Update status
        entry.status = "running"
        entry.started_at = datetime.utcnow()
        session.add(entry)
        await session.commit()

        try:
            # 1. Prepare assets (every asset in the DB)
            if not assets:
                # In a real scenario, we'd query the OHLCV loader for available assets
                # For now, let's use a broad list
                assets = ["BTC", "ETH", "SOL", "BNB", "ADA", "XRP", "DOT", "LINK", "MATIC", "AVAX"]

            # 2. Setup Backtest Engine
            # entry.assigned_patterns is the agent's {"base": [...]} dict of
            # EMBEDDED patterns (entry/exit conditions inline) -- NOT a list of
            # pattern IDs. The old code did Pattern.pattern_id.in_(<dict>) which
            # iterates the dict's keys (["base"]) -> 0 patterns -> engine.run
            # returned [] (no trades) -> every crucible entry scored 0 and
            # nothing graduated. Extract the embedded patterns (and hydrate any
            # bare reference-IDs from the Pattern table) and pass them as
            # pattern_copies so the engine resolves them directly.
            from ...Agents.Services.backtest_service import _extract_pattern_refs
            from ...Patterns.Models.pattern_models import Pattern

            embedded, ref_ids = _extract_pattern_refs(entry)
            pattern_defs = {
                p["pattern_id"]: {
                    "entry_conditions": p.get("entry_conditions"),
                    "exit_conditions": p.get("exit_conditions"),
                    "fitness_score": p.get("fitness_score"),
                }
                for p in embedded
                if p.get("pattern_id")
            }
            if ref_ids:
                for p in (await session.exec(select(Pattern).where(Pattern.pattern_id.in_(ref_ids)))).all():
                    pattern_defs[p.pattern_id] = {
                        "entry_conditions": p.entry_conditions,
                        "exit_conditions": p.exit_conditions,
                        "fitness_score": p.fitness_score,
                    }
                    embedded.append(
                        {
                            "pattern_id": p.pattern_id,
                            "entry_conditions": p.entry_conditions,
                            "exit_conditions": p.exit_conditions,
                        }
                    )

            engine = create_backtest_engine(patterns=pattern_defs)
            engine.apply_bear_protection = True  # crucible must test WITH the defensive overlay

            # 3. Create AgentRecord for the snapshot
            # 2026-04-08: AgentRecord requires `agent_name` (no default).
            # CrucibleEntry doesn't store the original agent name; use the
            # agent_id as the display name for the snapshot since it's only
            # used for logging/display in the AgentRecord context.
            agent_record = AgentRecord(
                agent_id=entry.agent_id,
                agent_name=entry.agent_id,
                traits=entry.traits,
                pattern_ids=[p["pattern_id"] for p in embedded if p.get("pattern_id")],
                pattern_copies=embedded,  # full pattern data -> engine resolves directly
                pattern_weights=entry.pattern_weights,
                generation=0,  # Snapshot is generation 0 / frozen
            )

            # 4. Run Backtest on ALL assets, ALL timeframes, RECENT data only (OOS gauntlet)
            # Crucible tests generalization: multi-timeframe on recent 6-month data
            from datetime import timedelta

            oos_cutoff = datetime.utcnow() - timedelta(days=180)
            crucible_timeframes = ["1m", "5m", "15m", "1h", "4h", "1d"]

            all_trades = []
            for tf in crucible_timeframes:
                tf_trades = engine.run(
                    agent=agent_record,
                    dataset={
                        "assets": assets,
                        "timeframe": tf,
                        "start_ts": int(oos_cutoff.timestamp() * 1000),
                    },
                )
                all_trades.extend(tf_trades)

            # 5. Calculate Metrics and Regime Scores
            # Scored on the REAL fitness (Sortino + Alpha vs buy-and-hold), not the
            # old inflated Sharpe+ROI gate. benchmark_pct = basket B&H over the OOS window.
            benchmark_pct = await self._compute_basket_bah(
                session, assets, int(oos_cutoff.timestamp() * 1000)
            )
            metrics = self._calculate_crucible_metrics(all_trades, benchmark_pct)

            # 6. Update Entry
            entry.overall_fitness = metrics["overall_fitness"]
            entry.regime_scores = metrics["regime_scores"]
            entry.status = "completed"
            entry.completed_at = datetime.utcnow()

            # Calculate final balance (relative to metrics)
            entry.current_balance = self.starting_balance * (1 + (metrics["total_pnl_pct"] / 100))

            session.add(entry)
            await session.commit()

            # 7. WISDOM GENERATION: Extract wisdom from successful Crucible completion
            wisdom_id = None
            try:
                from .wisdom_service import WisdomTransferService

                wisdom_service = WisdomTransferService()
                wisdom = await wisdom_service.generate_wisdom_from_entry(
                    session=session,
                    entry_id=entry_id,
                    use_llm=True,  # Use LLM if available, fall back to heuristic
                )
                if wisdom:
                    wisdom_id = wisdom.id
                    print(f"[Crucible] Generated wisdom {wisdom_id} from entry {entry_id}")
            except Exception as e:
                print(f"[Crucible] Wisdom generation failed for entry {entry_id}: {e}")

            # 8. AUTO-GRADUATE: paper-trade only if the agent shows positive BTC
            # alpha across 2+ DISTINCT regimes (agent_backtest_runs, regime-
            # classified). This REPLACES the old overall_fitness>=40 autopass,
            # whose inflated additive-ROI magnitude let weak agents graduate.
            from ...Config.live_trading_gates import passes_multi_regime_alpha

            # Best-effort: a graduation-check failure must never fail the crucible
            # run itself (the test result is already computed above). Self-contained:
            # per-regime BTC alpha from THIS run's own OOS trades.
            try:
                _now_ms = int(datetime.utcnow().timestamp() * 1000)
                regime_alphas = await self._btc_regime_alphas(
                    session, all_trades, int(oos_cutoff.timestamp() * 1000), _now_ms
                )
            except Exception as _ge:
                print(f"[Crucible] regime-alpha computation failed for {entry.agent_id}: {_ge}")
                regime_alphas = {}
            graduates = passes_multi_regime_alpha(regime_alphas)
            print(
                f"[Crucible] {entry.agent_id[:8]} BTC regime alphas={{ {', '.join(f'{r}:{a:.1f}' for r, a in regime_alphas.items())} }} "
                f"-> graduates={graduates}"
            )
            paper_trading_started = False
            if graduates:
                try:
                    from ...Trading.Services.agent_paper_trading_service import AgentPaperTradingService

                    paper_service = AgentPaperTradingService()
                    paper_result = await paper_service.start_paper_trading(
                        session=session,
                        agent_id=entry.agent_id,
                        symbols=["BTC/USDT", "ETH/USDT", "SOL/USDT"],
                        initial_balance=50000.0,
                    )
                    paper_trading_started = "error" not in paper_result
                    if paper_trading_started:
                        _pos = {r: round(a, 1) for r, a in regime_alphas.items() if a > 0}
                        print(
                            f"[Crucible] GRADUATED: Agent {entry.agent_id} → paper trading "
                            f"(BTC +alpha in {len(_pos)} regimes: {_pos})"
                        )
                    else:
                        print(f"[Crucible] Paper trading start failed: {paper_result}")
                except Exception as pt_err:
                    print(f"[Crucible] Paper trading graduation failed: {pt_err}")

            return {
                "entry_id": entry_id,
                "status": "completed",
                "overall_fitness": entry.overall_fitness,
                "regime_scores": entry.regime_scores,
                "total_trades": len(all_trades),
                "wisdom_id": wisdom_id,
                "graduated_to_paper": paper_trading_started,
            }

        except Exception as e:
            entry.status = "failed"
            session.add(entry)
            await session.commit()
            print(f"[Crucible] Test failed for entry {entry_id}: {e}")
            return {"status": "failed", "error": str(e)}

    async def _btc_regime_alphas(
        self, session: AsyncSession, all_trades: list[Any], oos_cutoff_ms: int, now_ms: int, n_windows: int = 6
    ) -> dict[str, float]:
        """Self-contained per-regime BTC alpha from THIS crucible run's own trades.

        Slices the OOS period into n_windows, and for each window where the agent
        traded BTC: agent ROI = sum of BTC trade pnl_pct in the window, BTC B&H =
        first/last 1d close in the window, alpha = ROI - B&H, regime =
        classify_window_regime(B&H) (canonical P3+P4 taxonomy). Aggregates to
        {regime: mean_alpha}. Best-effort: returns {} on any data gap.
        """
        from Fast_Swarm.Agents.Services.backtest_service import aggregate_regime_alpha, classify_window_regime

        # BTC trades from this run, with a usable entry timestamp + pnl.
        btc_trades = [
            t
            for t in all_trades
            if str(getattr(t, "asset", "")).upper().startswith("BTC") and getattr(t, "entry_timestamp", 0)
        ]
        if not btc_trades:
            return {}

        # BTC 1d closes over the OOS window, for per-window buy&hold.
        from datetime import UTC, datetime

        try:
            rows = (
                await session.execute(
                    text(
                        "SELECT EXTRACT(EPOCH FROM time) * 1000 AS ts, close FROM enhanced_candles "
                        "WHERE symbol='BTC' AND timeframe='1d' AND time>=:s ORDER BY time ASC"
                    ),
                    {"s": datetime.fromtimestamp(oos_cutoff_ms / 1000, tz=UTC)},
                )
            ).fetchall()
        except Exception as e:
            print(f"[Crucible] BTC candle lookup failed: {e}")
            return {}
        closes = [(float(r[0]), float(r[1])) for r in rows if r[1] is not None and float(r[1]) > 0]
        if len(closes) < 2 or now_ms <= oos_cutoff_ms:
            return {}

        span = (now_ms - oos_cutoff_ms) / n_windows
        window_alphas: list[tuple[str, float]] = []
        for i in range(n_windows):
            w_start = oos_cutoff_ms + i * span
            w_end = w_start + span
            win = [(t, c) for t, c in closes if w_start <= t <= w_end]
            if len(win) < 2:
                continue
            bh = (win[-1][1] - win[0][1]) / win[0][1] * 100.0
            roi = sum(
                (getattr(t, "pnl_pct", 0.0) or 0.0)
                for t in btc_trades
                if w_start <= getattr(t, "entry_timestamp", 0) <= w_end
            )
            # Only score windows where the agent actually traded BTC.
            if not any(w_start <= getattr(t, "entry_timestamp", 0) <= w_end for t in btc_trades):
                continue
            window_alphas.append((classify_window_regime(bh), roi - bh))

        return aggregate_regime_alpha(window_alphas)

    async def _compute_basket_bah(self, session: AsyncSession, assets: list[str], start_ts_ms: int) -> float:
        """Equal-weight basket buy-and-hold % return over the window (1d closes).

        Used as benchmark_pct so the crucible scores ALPHA (agent vs holding),
        not raw return. Assets with no candle coverage are skipped.
        """
        from datetime import UTC, datetime

        start_dt = datetime.fromtimestamp(start_ts_ms / 1000, tz=UTC)
        rets: list[float] = []
        try:
            for a in assets:
                row = (
                    await session.execute(
                        text(
                            "SELECT (array_agg(close ORDER BY time ASC))[1], "
                            "(array_agg(close ORDER BY time DESC))[1] "
                            "FROM enhanced_candles WHERE symbol=:a AND timeframe='1d' AND time>=:s"
                        ),
                        {"a": a.replace("-USD", "").replace("/USDT", "").replace("USDT", ""), "s": start_dt},
                    )
                ).fetchone()
                if row and row[0] is not None and float(row[0]) > 0:
                    rets.append((float(row[1]) - float(row[0])) / float(row[0]) * 100.0)
        except Exception as e:
            print(f"[Crucible] B&H benchmark lookup failed, using 0.0: {e}")
            return 0.0
        return sum(rets) / len(rets) if rets else 0.0

    def _calculate_crucible_metrics(self, trades: list[Any], benchmark_pct: float = 0.0) -> dict:
        """
        Calculate Crucible fitness on the REAL system metric: Sortino + Alpha
        (vs the basket buy-and-hold benchmark_pct), via fitness_service. This
        replaces the old inflated (sharpe*10 + win_rate*50 + roi/100*20 - dd) gate
        whose additive ROI term let agents graduate with fitness in the thousands.
        The EV gate inside calculate_fitness blocks NEGATIVE-alpha agents (fitness 0).
        """
        if not trades:
            return {
                "overall_fitness": 0.0,
                "total_pnl_pct": 0.0,
                "regime_scores": {"bull": 0.0, "bear": 0.0, "chop": 0.0, "lowvol": 0.0},
                "metrics": {},
            }

        # Lazy import (matches the in-function import pattern used for Pattern here)
        # to avoid changing the module load graph and re-registering SQLModel tables.
        from Fast_Swarm.Agents.Services.fitness_service import TradeData, calculate_fitness

        # Use the standard backtest metrics (for total_pnl_pct + regime mapping).
        metrics = calculate_backtest_metrics(trades)

        # Overall fitness = real Sortino+Alpha fitness (0-100) with the B&H benchmark.
        trade_data = [
            TradeData(
                pnl=(t.pnl_pct or 0.0),
                pnl_pct=(t.pnl_pct or 0.0),
                is_win=(t.pnl_pct or 0.0) > 0,
            )
            for t in trades
        ]
        overall_fitness = float(calculate_fitness(trade_data, benchmark_pct=benchmark_pct).fitness_score)

        # Build regime map from trade data
        regime_map = {}
        for trade in trades:
            trade_id = getattr(trade, "trade_id", None)
            regime = getattr(trade, "regime", "unknown")
            if trade_id:
                regime_map[trade_id] = regime.lower() if regime else "unknown"

        # Calculate per-regime fitness using standard formula
        regime_metrics = calculate_metrics_by_regime(trades, regime_map)

        # Extract just the fitness scores for each regime
        regime_scores = {
            "bull": regime_metrics.get("bull", {}).get("fitness", 0.0),
            "bear": regime_metrics.get("bear", {}).get("fitness", 0.0),
            "chop": regime_metrics.get("chop", {}).get("fitness", 0.0),
            "lowvol": regime_metrics.get("lowvol", {}).get("fitness", 0.0),
        }

        return {
            "overall_fitness": overall_fitness,
            "total_pnl_pct": metrics.get("total_roi_pct", 0.0),
            "regime_scores": regime_scores,
            "metrics": metrics,  # Include full metrics for transparency
        }
