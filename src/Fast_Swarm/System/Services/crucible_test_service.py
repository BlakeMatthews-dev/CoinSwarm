"""
Crucible Test Service - Run mass walk-forward validation on frozen agents.

Tests agents on every asset/candle with $50k paper money.
Scores overall fitness and per-regime (bull, bear, chop, lowvol) fitness.

NOTE: Uses the SAME fitness formula as the main backtest service.
The Crucible is just a more rigorous backtest, not a different scoring system.
"""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.Agents.Services.fitness_service import TradeData
from Fast_Swarm.Config.feature_flags import get_fitness_impl
from Fast_Swarm.local_agents.backtest.engine import create_backtest_engine
from Fast_Swarm.local_agents.core.state import AgentRecord
from Fast_Swarm.Metrics.metrics_engine import (
    calculate_calmar,
    calculate_max_drawdown,
    calculate_sharpe,
    calculate_sortino,
)

from ..Models.crucible_models import CrucibleEntry


def _get_calculate_fitness():
    impl = get_fitness_impl()
    if impl and hasattr(impl, "calculate_fitness"):
        return impl.calculate_fitness
    from Fast_Swarm.Agents.Services.fitness_service import calculate_fitness

    return calculate_fitness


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
        entry.started_at = datetime.now(UTC)
        session.add(entry)
        await session.commit()

        try:
            # 1. Prepare assets (every asset in the DB)
            if not assets:
                # In a real scenario, we'd query the OHLCV loader for available assets
                # For now, let's use a broad list
                assets = ["BTC", "ETH", "SOL", "BNB", "ADA", "XRP", "DOT", "LINK", "MATIC", "AVAX"]

            # 2. Setup Backtest Engine
            # We need to map patterns to the format the engine expects
            from ...Patterns.Models.pattern_models import Pattern

            pattern_result = await session.exec(select(Pattern).where(Pattern.pattern_id.in_(entry.assigned_patterns)))
            patterns_list = pattern_result.all()
            pattern_defs = {
                p.pattern_id: {
                    "entry_conditions": p.entry_conditions,
                    "exit_conditions": p.exit_conditions,
                    "fitness_score": p.fitness_score,
                }
                for p in patterns_list
            }

            engine = create_backtest_engine(patterns=pattern_defs)

            # 3. Create AgentRecord for the snapshot
            # 2026-04-08: AgentRecord requires `agent_name` (no default).
            # CrucibleEntry doesn't store the original agent name; use the
            # agent_id as the display name for the snapshot since it's only
            # used for logging/display in the AgentRecord context.
            agent_record = AgentRecord(
                agent_id=entry.agent_id,
                agent_name=entry.agent_id,
                traits=entry.traits,
                pattern_ids=entry.assigned_patterns,
                pattern_weights=entry.pattern_weights,
                generation=0,  # Snapshot is generation 0 / frozen
            )

            # 4. Run Backtest on ALL assets, ALL timeframes, RECENT data only (OOS gauntlet)
            # Crucible tests generalization: multi-timeframe on recent 6-month data
            from datetime import timedelta

            oos_cutoff = datetime.now(UTC) - timedelta(days=180)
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
            # Scored on overall fitness + every regime type (bull, bear, chop, lowvol)
            metrics = self._calculate_crucible_metrics(all_trades)

            # 6. Update Entry
            entry.overall_fitness = metrics["overall_fitness"]
            entry.regime_scores = metrics["regime_scores"]
            entry.status = "completed"
            entry.completed_at = datetime.now(UTC)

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

            # 8. AUTO-GRADUATE: Start paper trading if fitness exceeds threshold
            GRADUATION_THRESHOLD = 40.0  # Minimum Crucible fitness to paper trade
            paper_trading_started = False
            if entry.overall_fitness and entry.overall_fitness >= GRADUATION_THRESHOLD:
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
                        print(
                            f"[Crucible] GRADUATED: Agent {entry.agent_id} → paper trading (fitness={entry.overall_fitness:.1f})"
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

    def _calculate_crucible_metrics(self, trades: list[Any]) -> dict:
        """
        Calculate metrics for Crucible snapshots.

        Uses the SAME fitness pipeline as the production backtest service
        (Agents.Services.backtest_service): QuantStats-backed Sharpe/Sortino/Calmar
        and the 100-point fitness model from fitness_service.calculate_fitness.
        """
        if not trades:
            return {
                "overall_fitness": 0.0,
                "total_pnl_pct": 0.0,
                "regime_scores": {"bull": 0.0, "bear": 0.0, "chop": 0.0, "lowvol": 0.0},
                "metrics": {},
            }

        import math
        from collections import defaultdict

        finite_trades = [t for t in trades if t.pnl_pct is not None and math.isfinite(t.pnl_pct)]

        total_trades = len(trades)
        wins = sum(1 for t in finite_trades if t.pnl_pct > 0)
        win_rate = wins / total_trades if total_trades > 0 else 0

        returns = [t.pnl_pct for t in finite_trades]
        returns_decimal = [r / 100.0 for r in returns]

        sharpe = calculate_sharpe(returns_decimal) if len(returns) > 1 else 0.0
        sortino = calculate_sortino(returns_decimal) if len(returns) > 1 else 0.0
        max_dd = calculate_max_drawdown(returns_decimal) * 100
        calmar = calculate_calmar(returns_decimal) if len(returns) > 1 else 0.0
        total_roi_pct = sum(returns)

        trade_data_list = [
            TradeData(
                pnl=t.pnl_pct,
                pnl_pct=t.pnl_pct,
                is_win=(t.pnl_pct > 0) if t.pnl_pct else False,
                entry_price=getattr(t, "entry_price", 0.0) or 0.0,
                exit_price=getattr(t, "exit_price", 0.0) or 0.0,
                size=getattr(t, "size", 0.0) or 0.0,
            )
            for t in finite_trades
            if t.pnl_pct is not None
        ]

        if trade_data_list:
            fitness_result = _get_calculate_fitness()(trade_data_list)
            overall_fitness = fitness_result.fitness_score
        else:
            overall_fitness = 0.0

        metrics = {
            "total_trades": total_trades,
            "win_rate": win_rate,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "max_drawdown_pct": max_dd,
            "total_roi_pct": total_roi_pct,
        }

        by_regime: dict[str, list] = defaultdict(list)
        for trade in trades:
            regime = getattr(trade, "regime", None) or getattr(trade, "_window_regime", "unknown")
            regime = regime.lower() if regime else "unknown"
            by_regime[regime].append(trade)

        regime_scores = {"bull": 0.0, "bear": 0.0, "chop": 0.0, "lowvol": 0.0}
        for regime, regime_trades in by_regime.items():
            if len(regime_trades) < 5:
                continue
            regime_finite = [t for t in regime_trades if t.pnl_pct is not None and math.isfinite(t.pnl_pct)]
            if not regime_finite:
                continue
            regime_td = [
                TradeData(
                    pnl=t.pnl_pct,
                    pnl_pct=t.pnl_pct,
                    is_win=(t.pnl_pct > 0) if t.pnl_pct else False,
                    entry_price=getattr(t, "entry_price", 0.0) or 0.0,
                    exit_price=getattr(t, "exit_price", 0.0) or 0.0,
                    size=getattr(t, "size", 0.0) or 0.0,
                )
                for t in regime_finite
                if t.pnl_pct is not None
            ]
            if regime_td:
                regime_result = _get_calculate_fitness()(regime_td)
                fitness = regime_result.fitness_score
            else:
                fitness = 0.0
            if regime in regime_scores:
                regime_scores[regime] = fitness

        return {
            "overall_fitness": overall_fitness,
            "total_pnl_pct": total_roi_pct,
            "regime_scores": regime_scores,
            "metrics": metrics,
        }
