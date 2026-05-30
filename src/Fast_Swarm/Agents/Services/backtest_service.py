"""
Agent Backtest Service - Run backtests for agents.

This service handles backtesting agents using the LocalBacktestEngine.
Updates agent stats (fitness, sharpe, etc.) in the database.
All data comes from PostgreSQL enhanced_candles table (5.2M+ rows).
"""

import asyncio
import sys
from datetime import datetime
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

# Add local_agents to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "local_agents"))

import contextlib

from Fast_Swarm.local_agents.backtest.data import OHLCVLoader, preload_candles_for_windows
from Fast_Swarm.local_agents.backtest.engine import BacktestConfig, LocalBacktestEngine
from Fast_Swarm.local_agents.core.canonical_periods import (
    get_canonical_periods_for_backtesting,
)
from Fast_Swarm.local_agents.core.state import AgentRecord
from Fast_Swarm.local_agents.core.traits import AgentTraits
from Fast_Swarm.local_agents.shared.llm_client import AIZoneMode

from ...Trades.Services.trade_service import persist_trades
from ..Models.agent_models import Agent
from .fitness_service import TradeData, calculate_fitness


def classify_window_regime(benchmark_pct: float) -> str:
    """Canonical market-regime label from a window's buy&hold return %.

    Shared by BOTH agent-backtest paths so fitness_by_regime uses ONE taxonomy
    (previously backtest_agents labelled windows "random" from the window-pool
    name while the orchestrator path classified by benchmark -> the same agent's
    scalar sortino and fitness_by_regime could come from different runs). This
    is the market regime, NOT the window sampling mode.
    """
    if benchmark_pct > 15:
        return "bull"
    if benchmark_pct > 3:
        return "mild_bull"
    if benchmark_pct > -3:
        return "sideways"
    if benchmark_pct > -15:
        return "mild_bear"
    return "bear"


def compute_window_benchmark_pct(candles_df, start_ts, end_ts) -> float:
    """Buy&hold % return over [start_ts, end_ts] from a candles DataFrame.

    Returns 0.0 when the slice has <2 candles or the first close is non-positive
    (defensive: a missing benchmark must not crash scoring). Pure given the df.
    """
    try:
        if candles_df is None:
            return 0.0
        w = candles_df[(candles_df["timestamp"] >= start_ts) & (candles_df["timestamp"] <= end_ts)]
        if len(w) >= 2:
            first_close = float(w.iloc[0]["close"])
            last_close = float(w.iloc[-1]["close"])
            if first_close > 0:
                return ((last_close - first_close) / first_close) * 100
    except Exception:
        return 0.0
    return 0.0


def aggregate_regime_alpha(window_alphas: list[tuple[str, float]]) -> dict[str, float]:
    """Group (regime, alpha) window pairs into {regime: mean_alpha}.

    Pure. Used by the crucible's self-contained graduation bar: each BTC OOS
    window contributes one (regime, alpha) pair, aggregated to per-regime mean
    alpha, then passes_multi_regime_alpha counts regimes with positive mean.
    """
    from collections import defaultdict

    buckets: dict[str, list[float]] = defaultdict(list)
    for regime, alpha in window_alphas:
        if regime and alpha is not None:
            buckets[regime].append(alpha)
    return {r: (sum(v) / len(v)) for r, v in buckets.items() if v}


async def btc_regime_alphas(session, agent_id: str, symbol: str = "BTC") -> dict[str, float]:
    """Mean backtested alpha_pct per regime for an agent+symbol, from agent_backtest_runs.

    Returns {regime: mean_alpha_pct}. Empty when the agent has no completed runs
    for the symbol. This is the per-regime BTC-alpha signal the crucible
    graduation + live enrollment gate key off ("positive BTC alpha across 2+
    regimes") -- replacing the inflated overall_fitness autopass.
    """
    from sqlalchemy import text

    rows = await session.execute(
        text(
            "SELECT regime, avg(alpha_pct) AS a FROM agent_backtest_runs "
            "WHERE agent_id = :a AND symbol = :s AND alpha_pct IS NOT NULL AND regime IS NOT NULL "
            "GROUP BY regime"
        ),
        {"a": agent_id, "s": symbol},
    )
    return {r[0]: float(r[1]) for r in rows.all() if r[1] is not None}


def build_fitness_by_regime(window_metrics: list[dict], min_regime_trades: int = 5) -> dict[str, dict]:
    """Aggregate per-window metrics into a per-regime fitness dict.

    Shared by BOTH agent-backtest paths so fitness_by_regime is built ONE way
    from the (now canonical) per-window regimes. A regime needs >= min_regime_
    trades total to be included (statistical significance). Tolerant of the two
    paths' slightly different window-dict keys (max_drawdown vs max_drawdown_pct).
    """
    fbr: dict[str, dict] = {}
    for regime in {w["regime"] for w in window_metrics}:
        rws = [w for w in window_metrics if w["regime"] == regime and (w.get("trades") or 0) > 0]
        total = sum(w["trades"] for w in rws)
        if total < min_regime_trades:
            continue
        sharpe_w = [w["sharpe"] for w in rws if w.get("sharpe") is not None]
        sortino_w = [w["sortino"] for w in rws if w.get("sortino") is not None]
        calmar_w = [w["calmar"] for w in rws if w.get("calmar") is not None]
        fbr[regime] = {
            "fitness": sum(w["fitness"] * w["trades"] for w in rws) / total,
            "trades": total,
            "win_rate": sum((w.get("win_rate") or 0) * w["trades"] for w in rws) / total,
            "sharpe": sum(sharpe_w) / len(sharpe_w) if sharpe_w else None,
            "sortino": sum(sortino_w) / len(sortino_w) if sortino_w else None,
            "calmar": sum(calmar_w) / len(calmar_w) if calmar_w else None,
            "max_drawdown": max((w.get("max_drawdown") or w.get("max_drawdown_pct") or 0) for w in rws),
            "roi": sum((w.get("roi") or 0.0) * w["trades"] for w in rws) / total,
        }
    return fbr


def build_agent_run_rows(agent_id: str, window_metrics: list[dict], source: str = "agent_backtest") -> list[dict]:
    """Map enriched per-window metrics to ``agent_backtest_runs`` row dicts.

    Pure (no DB). Each window dict must carry the run-tracking fields added in
    ``backtest_agent_on_windows`` (asset/start_ts/end_ts/benchmark/alpha + the
    standard metrics); windows lacking them are skipped defensively. ``alpha``
    is the window's excess return = pnl% - buy&hold% (see caller).
    """
    rows: list[dict] = []
    for w in window_metrics:
        if w.get("asset") is None or w.get("start_ts") is None or w.get("end_ts") is None:
            continue
        trades = int(w.get("trades", 0) or 0)
        win_rate = w.get("win_rate")
        winning = round(win_rate * trades) if win_rate is not None else None
        rows.append(
            {
                "agent_id": agent_id,
                "symbol": w["asset"],
                "timeframe": w.get("timeframe", "1h"),
                "start_ts": int(w["start_ts"]),
                "end_ts": int(w["end_ts"]),
                "regime": w.get("regime"),
                "source": source,
                "total_trades": trades,
                "winning_trades": winning,
                "win_rate": win_rate,
                "total_pnl_pct": w.get("roi"),
                "max_drawdown_pct": w.get("max_drawdown_pct"),
                "sharpe_ratio": w.get("sharpe"),
                "sortino_ratio": w.get("sortino"),
                "calmar_ratio": w.get("calmar"),
                "benchmark_return_pct": w.get("benchmark"),
                "alpha_pct": w.get("alpha"),
                "fitness_score": w.get("fitness"),
            }
        )
    return rows


_AGENT_RUN_UPSERT_SQL = """
    INSERT INTO agent_backtest_runs
        (agent_id, symbol, timeframe, start_ts, end_ts, regime, source,
         total_trades, winning_trades, win_rate, total_pnl_pct, max_drawdown_pct,
         sharpe_ratio, sortino_ratio, calmar_ratio, benchmark_return_pct, alpha_pct, fitness_score)
    VALUES (:agent_id, :symbol, :timeframe, :start_ts, :end_ts, :regime, :source,
            :total_trades, :winning_trades, :win_rate, :total_pnl_pct, :max_drawdown_pct,
            :sharpe_ratio, :sortino_ratio, :calmar_ratio, :benchmark_return_pct, :alpha_pct, :fitness_score)
    ON CONFLICT (agent_id, symbol, timeframe, start_ts, end_ts) DO UPDATE SET
        regime = EXCLUDED.regime, source = EXCLUDED.source,
        total_trades = EXCLUDED.total_trades, winning_trades = EXCLUDED.winning_trades,
        win_rate = EXCLUDED.win_rate, total_pnl_pct = EXCLUDED.total_pnl_pct,
        max_drawdown_pct = EXCLUDED.max_drawdown_pct, sharpe_ratio = EXCLUDED.sharpe_ratio,
        sortino_ratio = EXCLUDED.sortino_ratio, calmar_ratio = EXCLUDED.calmar_ratio,
        benchmark_return_pct = EXCLUDED.benchmark_return_pct, alpha_pct = EXCLUDED.alpha_pct,
        fitness_score = EXCLUDED.fitness_score, run_at = NOW()
"""


def _extract_pattern_refs(agent) -> tuple[list[dict], list[str]]:
    """
    Extract pattern references from an agent's assigned_patterns field.

    Handles 3 forms of pattern assignment:
    1. Embedded patterns (dict with entry_conditions) -> returned in embedded_patterns list
    2. Reference IDs (strings) -> returned in reference_ids list
    3. Partial dicts (pattern_id but no conditions) -> ID extracted to reference_ids

    Args:
        agent: Agent object with assigned_patterns attribute

    Returns:
        Tuple of (embedded_patterns, reference_ids):
        - embedded_patterns: List of fully hydrated pattern dicts (have entry_conditions)
        - reference_ids: List of pattern ID strings that need DB lookup
    """
    embedded_patterns = []
    reference_ids = []

    assigned = agent.assigned_patterns or {}

    # Handle dict format ({"base": [...]})
    if isinstance(assigned, dict):
        base_patterns = assigned.get("base", [])
        for p in base_patterns:
            if p is None:
                continue
            if isinstance(p, str):
                # Form 2: String reference ID
                if p:  # Skip empty strings
                    reference_ids.append(p)
            elif isinstance(p, dict):
                # Check if it's a fully embedded pattern (has entry_conditions with content)
                if p.get("entry_conditions") and p.get("exit_conditions"):
                    # Form 1: Embedded pattern with conditions
                    embedded_patterns.append(p)
                else:
                    # Form 3: Partial dict - extract ID
                    pid = p.get("pattern_id", p.get("id", ""))
                    if pid:
                        reference_ids.append(pid)

    # Handle list format ([...patterns...])
    elif isinstance(assigned, list):
        for item in assigned:
            if item is None:
                continue
            if isinstance(item, str):
                # Form 2: String reference ID
                if item:  # Skip empty strings
                    reference_ids.append(item)
            elif isinstance(item, dict):
                # Check if it's a fully embedded pattern
                if item.get("entry_conditions") and item.get("exit_conditions"):
                    # Form 1: Embedded pattern with conditions
                    embedded_patterns.append(item)
                else:
                    # Form 3: Partial dict - extract ID
                    pid = item.get("pattern_id", item.get("id", ""))
                    if pid:
                        reference_ids.append(pid)

    return embedded_patterns, reference_ids


class AgentBacktestService:
    """Service for backtesting agents using PostgreSQL data."""

    # Window selection settings - use pre-generated pool
    WINDOWS_PER_BACKTEST = 10  # Select ~10 windows per run (increased as enrichment catches up)
    CANONICAL_WINDOWS_PER_REGIME = 4  # Max canonical windows per regime type

    # Regime importance weights for weighted fitness calculation
    # Higher weights = harder market conditions worth more in fitness
    REGIME_WEIGHTS: dict = None

    # Timeframes to test with window sizes (candles per window)
    TIMEFRAME_CONFIG: dict = None

    # Default timeframes to use if none specified
    # All timeframes for comprehensive coverage (random_1m, random_5m, etc.)
    DEFAULT_TIMEFRAMES: list = None

    def __init__(self):
        """
        Initialize backtest service.

        Data is loaded from PostgreSQL enhanced_candles table (5.2M+ rows)
        via the OHLCVLoader which queries the database directly.
        """
        # OHLCVLoader now uses PostgreSQL - no file path needed
        self.loader = OHLCVLoader()

        # Initialize mutable class attributes
        self.__class__.REGIME_WEIGHTS = {
            "bull": 0.5,
            "mild_bull": 0.8,
            "sideways": 2.0,
            "mild_bear": 2.5,
            "bear": 3.0,
            "crash": 3.0,
            "blowoff": 1.5,
            "recovery": 1.5,
            "volatile": 2.0,
            "winter": 2.0,
            "transition": 1.5,
            "random": 1.0,
        }
        self.__class__.TIMEFRAME_CONFIG = {
            "1m": {"candles": 1440, "label": "1d"},
            "5m": {"candles": 576, "label": "2d"},
            "15m": {"candles": 384, "label": "4d"},
            "1h": {"candles": 500, "label": "21d"},
            "4h": {"candles": 180, "label": "30d"},
            "1d": {"candles": 90, "label": "90d"},
        }
        self.__class__.DEFAULT_TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]

    async def _get_windows_from_pool(
        self,
        session: AsyncSession,
        agent_id: str | None = None,
        count: int | None = None,
    ) -> list[dict]:
        """
        Get random windows from the pre-generated pool.

        Uses the window pool (~15K windows) and selects a subset for this backtest.
        If agent_id provided, skips windows the agent has already tested.

        Args:
            session: Database session
            agent_id: Optional agent ID to check for already-tested windows
            count: Number of windows to select (default: WINDOWS_PER_BACKTEST)

        Returns:
            List of window dicts with asset/timeframe/start_ts/end_ts/regime
        """
        from Fast_Swarm.local_agents.backtest.windows import get_pool_stats, get_windows, is_initialized

        count = count or self.WINDOWS_PER_BACKTEST

        # Ensure pool is initialized
        if not is_initialized():
            print("[Backtest] WARNING: Window pool not initialized, using fallback")
            return []

        # Get windows from pool
        pool_windows = get_windows(count=count * 2)  # Get extra to filter tested ones

        # If we have an agent, filter out already-tested windows
        # Uses aggregation instead of LIMIT to get complete tested window set
        tested_window_keys = set()
        if agent_id:
            try:
                from sqlalchemy import text

                result = await session.execute(
                    text("""
                        SELECT symbol || '_' || timeframe || '_' ||
                               EXTRACT(EPOCH FROM entry_timestamp)::bigint as window_key
                        FROM backtest_trades_unified
                        WHERE agent_id = :agent_id
                        GROUP BY symbol, timeframe, entry_timestamp
                    """),
                    {"agent_id": agent_id},
                )
                tested_window_keys = {row[0] for row in result.fetchall()}
            except Exception as e:
                print(f"[Backtest] Could not fetch tested windows: {e}")

        # Convert pool windows to dict format, filtering already-tested
        windows = []
        for w in pool_windows:
            # Create a key to check if this window was tested
            window_key = f"{w.symbol}_{w.timeframe}_{w.start_ts // 1000}"

            # Skip if agent already tested this window
            if window_key in tested_window_keys:
                continue

            windows.append(
                {
                    "asset": w.symbol,
                    "timeframe": w.timeframe,
                    "start_ts": w.start_ts,
                    "end_ts": w.end_ts,
                    "regime": f"random_{w.timeframe}",
                }
            )

            if len(windows) >= count:
                break

        stats = get_pool_stats()
        skipped = len(tested_window_keys) if tested_window_keys else 0
        print(
            f"[Backtest] Selected {len(windows)} windows from pool of {stats['pool_size']} (skipped {skipped} already tested)"
        )

        return windows

    async def _get_all_test_windows(
        self,
        session: AsyncSession,
        assets: list[str],
        timeframes: list[str] | None = None,
        include_canonical: bool = True,
        agent_id: str | None = None,
    ) -> list[dict]:
        """
        Get test windows from pool + canonical periods.

        This ensures agents are tested on:
        1. Random windows from pool (~50 per run, skipping already-tested)
        2. Canonical periods (FTX collapse, COVID crash, 2017 bull, etc.)

        Returns windows grouped by regime for per-regime fitness tracking.
        """
        all_windows = []

        # 1. Get random windows from pre-generated pool (skips already-tested)
        random_windows = await self._get_windows_from_pool(
            session,
            agent_id=agent_id,
            count=self.WINDOWS_PER_BACKTEST,
        )
        all_windows.extend(random_windows)

        # 2. Add canonical periods (historical events) - limited per regime
        if include_canonical:
            # Get canonical periods for these assets
            canonical_timeframes = timeframes or ["1h"]
            canonical_tf = "1h" if "1h" in canonical_timeframes else canonical_timeframes[0]

            canonical = get_canonical_periods_for_backtesting(
                assets=assets,
                timeframes=[canonical_tf],
                regimes=None,  # All regimes: crash, bull, bear, blowoff, recovery, sideways
            )

            # Limit canonical windows per regime to avoid overwhelming random windows
            regime_counts = {}
            for period in canonical:
                regime = period["regime"]
                if regime_counts.get(regime, 0) >= self.CANONICAL_WINDOWS_PER_REGIME:
                    continue
                regime_counts[regime] = regime_counts.get(regime, 0) + 1

                all_windows.append(
                    {
                        "asset": period["asset"],
                        "timeframe": period["timeframe"],
                        "start_ts": period["start_ts"],
                        "end_ts": period["end_ts"],
                        "regime": regime,
                        "period_name": period["name"],
                        "description": period.get("description", ""),
                    }
                )

            canonical_added = sum(regime_counts.values())
            print(
                f"[Backtest] Added {canonical_added} canonical periods (max {self.CANONICAL_WINDOWS_PER_REGIME}/regime)"
            )

        # Summary
        regime_counts = {}
        for w in all_windows:
            regime = w.get("regime", "unknown")
            regime_counts[regime] = regime_counts.get(regime, 0) + 1

        print(f"[Backtest] Total test windows: {len(all_windows)}")
        regime_summary = ", ".join(f"{r}:{c}" for r, c in sorted(regime_counts.items()))
        print(f"[Backtest] By regime: {regime_summary}")

        return all_windows

    async def backtest_agents(
        self,
        session: AsyncSession,
        agent_ids: list[str],
        assets: list[str] | None = None,
        timeframe: str = "1h",
        history_bars: int = 500,
        canonical_periods: list[dict] | None = None,
        min_start_ts: int | None = None,
        timeframes_override: list[str] | None = None,
    ) -> dict[str, dict]:
        """
        Run backtests for multiple agents.

        Args:
            session: Database session
            agent_ids: List of agent IDs to backtest
            assets: List of assets to test (default: BTC/USDT, ETH/USDT, SOL/USDT)
            timeframe: Timeframe for backtesting
            history_bars: Number of historical bars to use
            canonical_periods: Optional list of canonical periods with regime labels.
                Each dict should have: {regime, asset, start_ts, end_ts}
                Example: [{"regime": "crash", "asset": "BTC", "start_ts": 1583625600000, "end_ts": 1584230400000}]

        Returns:
            Dict mapping agent_id to backtest results
        """
        if assets is None:
            assets = ["BTC/USDT", "ETH/USDT", "SOL/USDT"]

        results = {}

        # Get agents from DB
        result = await session.exec(select(Agent).where(Agent.agent_id.in_(agent_ids)))
        agents = result.all()

        from ...Patterns.Models.pattern_models import Pattern

        # Clean asset names (remove /USDT suffix)
        clean_assets = [a.replace("/USDT", "").replace("-USD", "") for a in assets]

        for agent in agents:
            # Use savepoint so one agent's failure doesn't poison the session
            with contextlib.suppress(Exception):
                await session.execute(text("SAVEPOINT agent_backtest"))

            # Get FRESH random windows each cycle — don't skip tested windows
            # This ensures evolution sees different market conditions each generation
            test_timeframes = timeframes_override or self.DEFAULT_TIMEFRAMES
            all_windows = await self._get_all_test_windows(
                session,
                assets=clean_assets,
                timeframes=test_timeframes,
                include_canonical=bool(not min_start_ts),
                agent_id=None,  # Don't skip — fresh random windows each run
            )

            # Apply temporal filter for OOS validation
            if min_start_ts and all_windows:
                all_windows = [w for w in all_windows if w.get("start_ts", 0) >= min_start_ts]

            # Preload candle data for this agent's windows
            preloaded_candles = {}
            if all_windows:
                from dataclasses import dataclass

                @dataclass
                class WindowAdapter:
                    symbol: str
                    timeframe: str
                    start_ts: int
                    end_ts: int

                window_adapters = [
                    WindowAdapter(
                        symbol=w["asset"],
                        timeframe=w.get("timeframe", timeframe),
                        start_ts=w["start_ts"],
                        end_ts=w["end_ts"],
                    )
                    for w in all_windows
                ]

                # DR 2026-04-08: was a bare sync call to preload_candles_for_windows
                # which blocks the asyncio event loop for the entire candle preload
                # (multi-row enhanced_candles scans + enrichment lock waits inside).
                # That blocking was the root cause of the EvolutionCycle Phase 1 hang
                # we observed every cycle since the Linux migration. Wrapping in
                # to_thread releases the loop while the sync work runs on a worker
                # thread.
                preloaded_candles = await asyncio.to_thread(preload_candles_for_windows, window_adapters, self.loader)

            try:
                # Extract agent's patterns using hydrate-once pattern:
                # - Embedded patterns (have entry_conditions) → use directly
                # - Reference IDs (strings) → query only those IDs, persist back
                agent_patterns = []
                reference_ids = []
                assigned = agent.assigned_patterns or {}

                if isinstance(assigned, dict):
                    base_patterns = assigned.get("base", [])
                    for p in base_patterns:
                        if isinstance(p, str):
                            reference_ids.append(p)
                        elif isinstance(p, dict):
                            if p.get("entry_conditions") and p.get("exit_conditions"):
                                agent_patterns.append(p)
                            else:
                                pid = p.get("pattern_id", p.get("id", ""))
                                if pid:
                                    reference_ids.append(pid)
                elif isinstance(assigned, list):
                    for item in assigned:
                        if isinstance(item, str):
                            reference_ids.append(item)

                # Hydrate reference IDs (only query what we need)
                if reference_ids:
                    pattern_result = await session.exec(select(Pattern).where(Pattern.pattern_id.in_(reference_ids)))
                    fetched_patterns = pattern_result.all()

                    for p in fetched_patterns:
                        hydrated = {
                            "pattern_id": p.pattern_id,
                            "name": p.name,
                            "entry_conditions": p.entry_conditions,
                            "exit_conditions": p.exit_conditions,
                        }
                        agent_patterns.append(hydrated)

                    # Persist hydrated patterns back to agent
                    if fetched_patterns:
                        agent.assigned_patterns = {"base": agent_patterns}
                        session.add(agent)
                        print(f"[Backtest] {agent.agent_id[:8]}: Hydrated {len(fetched_patterns)} pattern refs")

                if not agent_patterns:
                    print(f"Agent {agent.agent_id} has no valid patterns, skipping")
                    continue

                # Create backtest config from agent traits
                # Note: from_traits() computes stop_loss, take_profit, position_size from traits
                traits_dict = agent.traits if isinstance(agent.traits, dict) else agent.traits.__dict__

                # Filter to known AgentTraits fields (some old agents have deprecated fields)
                from dataclasses import fields as dataclass_fields

                known_fields = {f.name for f in dataclass_fields(AgentTraits)}
                filtered_traits = {k: v for k, v in traits_dict.items() if k in known_fields}

                agent_traits = AgentTraits(**filtered_traits)
                config = BacktestConfig.from_traits(agent_traits)

                # Build pattern dict for engine
                pattern_dict = {p["pattern_id"]: p for p in agent_patterns}

                # Create AgentRecord for the backtest engine
                agent_record = AgentRecord(
                    agent_id=agent.agent_id,
                    agent_name=agent.name,
                    generation=agent.generation,
                    traits=traits_dict,
                    pattern_ids=[p["pattern_id"] for p in agent_patterns],
                    pattern_weights=agent.pattern_weights or {},
                    trading_philosophy=agent.trading_philosophy or "",
                )

                # Create backtest engine with patterns, preloaded data, and LLM for uncertainty zone
                engine = LocalBacktestEngine(
                    loader=self.loader,
                    config=config,
                    patterns=pattern_dict,
                    ai_zone_mode=AIZoneMode.LLM,  # Use Ollama for AI decisions in uncertainty zone
                    preloaded_candles=preloaded_candles,  # OPTIMIZATION: Reuse preloaded data
                )

                # Run backtests using preloaded windows (generated once for all agents)
                # OPTIMIZED: Calculate metrics at window level, aggregate up (avoids O(n²) trade storage)
                all_trades = []  # Only for persistence, not metrics
                window_metrics = []  # Store per-window metrics for aggregation

                if all_windows:
                    # Summarize window distribution
                    regime_counts = {}
                    for w in all_windows:
                        regime = w.get("regime", "unknown")
                        regime_counts[regime] = regime_counts.get(regime, 0) + 1
                    regime_summary = ", ".join(f"{r}:{c}" for r, c in sorted(regime_counts.items()))
                    print(f"[Backtest] Agent {agent.agent_id}: Testing {len(all_windows)} windows [{regime_summary}]")

                    # Run backtest for each window - calculate metrics IMMEDIATELY per window
                    for window in all_windows:
                        window_tf = window.get("timeframe", timeframe)
                        dataset = {
                            "assets": [window["asset"]],
                            "timeframe": window_tf,
                            "start_ts": window["start_ts"],
                            "end_ts": window["end_ts"],
                        }
                        window_trades = engine.run(agent=agent_record, dataset=dataset)

                        # Keep trades only for persistence (not for re-calculating metrics)
                        all_trades.extend(window_trades)

                        # Canonical benchmark-based regime (shared taxonomy with the
                        # orchestrator path) instead of the window-pool "random" sampling
                        # label, and make fitness alpha-aware (benchmark was ignored here).
                        cache_key = f"{window['asset']}_{window_tf}"
                        wdf = preloaded_candles.get(cache_key) if preloaded_candles else None
                        benchmark_pct = compute_window_benchmark_pct(wdf, window["start_ts"], window["end_ts"])
                        regime = classify_window_regime(benchmark_pct)

                        # Calculate metrics for THIS WINDOW immediately (O(1) per window)
                        w_metrics = self._calculate_metrics(window_trades, benchmark_pct=benchmark_pct)
                        window_metrics.append(
                            {
                                "regime": regime,
                                "timeframe": window_tf,
                                "trades": len(window_trades),
                                "fitness": w_metrics.get("fitness_score", 0.0),
                                "sharpe": w_metrics.get("sharpe_ratio"),
                                "sortino": w_metrics.get("sortino_ratio"),
                                "calmar": w_metrics.get("calmar_ratio"),
                                "max_drawdown": w_metrics.get("max_drawdown_pct", 0.0),
                                "win_rate": w_metrics.get("win_rate"),
                                "roi": w_metrics.get("annualized_roi_pct", 0.0),
                                "pnl": w_metrics.get("total_pnl", 0.0),
                            }
                        )
                else:
                    # Fallback: full dataset (shouldn't happen)
                    print(f"[Backtest] Agent {agent.agent_id}: No windows generated, using full dataset")
                    all_trades = engine.run(
                        agent=agent_record, dataset={"assets": clean_assets, "timeframe": timeframe}
                    )
                    w_metrics = self._calculate_metrics(all_trades)
                    window_metrics.append(
                        {
                            "regime": "full",
                            "timeframe": timeframe,
                            "trades": len(all_trades),
                            "fitness": w_metrics.get("fitness_score", 0.0),
                            "sharpe": w_metrics.get("sharpe_ratio"),
                            "sortino": w_metrics.get("sortino_ratio"),
                            "calmar": w_metrics.get("calmar_ratio"),
                            "max_drawdown": w_metrics.get("max_drawdown_pct", 0.0),
                            "win_rate": w_metrics.get("win_rate"),
                            "roi": w_metrics.get("annualized_roi_pct", 0.0),
                            "pnl": w_metrics.get("total_pnl", 0.0),
                        }
                    )

                # Persist trades to backtest_trades_unified table
                if all_trades:
                    try:
                        trades_persisted = await persist_trades(
                            session,
                            all_trades,
                            source="evolution_backtest",
                            timeframe=timeframe,
                            fetch_indicators=True,  # Enable for pattern discovery
                        )
                        if trades_persisted == 0 and len(all_trades) > 0:
                            print(
                                f"[Backtest] WARNING: Agent {agent.agent_id} generated {len(all_trades)} trades "
                                f"but 0 were persisted. Check [Trade Persist] logs above for details."
                            )
                        elif trades_persisted < len(all_trades):
                            print(
                                f"[Backtest] PARTIAL: Agent {agent.agent_id}: Only {trades_persisted}/{len(all_trades)} "
                                f"trades persisted. Check [Trade Persist] logs for failures."
                            )
                        else:
                            print(
                                f"[Backtest] Agent {agent.agent_id}: Persisted {trades_persisted} trades to backtest_trades_unified"
                            )
                    except Exception as persist_error:
                        print(
                            f"[Backtest] TRADE PERSIST FAILED for agent {agent.agent_id}: "
                            f"{type(persist_error).__name__}: {persist_error}"
                        )
                        print(f"[Backtest] Trade count that failed: {len(all_trades)}")
                        # Don't fail the whole backtest - agent metrics are still valid
                else:
                    print(
                        f"[Backtest] Agent {agent.agent_id}: No trades generated (patterns may not have matched any candles)"
                    )

                # AGGREGATE: Calculate overall metrics from window-level data
                # This is O(windows) not O(trades) - much faster
                total_trades = sum(w["trades"] for w in window_metrics)
                total_pnl = sum(w["pnl"] for w in window_metrics)

                # Weighted average for ratios (weight by trade count)
                valid_windows = [w for w in window_metrics if w["trades"] > 0]
                if valid_windows:
                    total_w = sum(w["trades"] for w in valid_windows)
                    avg_fitness = sum(w["fitness"] * w["trades"] for w in valid_windows) / total_w
                    avg_win_rate = sum((w["win_rate"] or 0) * w["trades"] for w in valid_windows) / total_w
                    # Sharpe: average across windows (each window is independent experiment)
                    sharpe_windows = [w for w in valid_windows if w.get("sharpe") is not None]
                    avg_sharpe = (
                        sum(w["sharpe"] for w in sharpe_windows) / len(sharpe_windows) if sharpe_windows else None
                    )
                    # Sortino: average across windows
                    sortino_windows = [w for w in valid_windows if w.get("sortino") is not None]
                    avg_sortino = (
                        sum(w["sortino"] for w in sortino_windows) / len(sortino_windows) if sortino_windows else None
                    )
                    # Calmar: average across windows
                    calmar_windows = [w for w in valid_windows if w.get("calmar") is not None]
                    avg_calmar = (
                        sum(w["calmar"] for w in calmar_windows) / len(calmar_windows) if calmar_windows else None
                    )
                    # Max drawdown: take worst (highest) across all windows
                    max_dd = max((w.get("max_drawdown") or 0) for w in valid_windows)
                    avg_roi = sum(w["roi"] * w["trades"] for w in valid_windows) / total_w
                else:
                    avg_fitness = 0.0
                    avg_win_rate = None
                    avg_sharpe = None
                    avg_sortino = None
                    avg_calmar = None
                    max_dd = 0.0
                    avg_roi = 0.0

                metrics = {
                    "total_trades": total_trades,
                    "fitness_score": avg_fitness,
                    "sharpe_ratio": avg_sharpe,
                    "sortino_ratio": avg_sortino,
                    "calmar_ratio": avg_calmar,
                    "max_drawdown_pct": max_dd,
                    "win_rate": avg_win_rate,
                    "annualized_roi_pct": avg_roi,
                    "total_pnl": total_pnl,
                }

                # AGGREGATE by regime: group window metrics, average
                # NOW INCLUDES: sortino, calmar, max_drawdown per regime
                fitness_by_regime = build_fitness_by_regime(window_metrics)
                unique_regimes = {w["regime"] for w in window_metrics}

                if fitness_by_regime:
                    regime_str = ", ".join(f"{r}={d['fitness']:.1f}" for r, d in fitness_by_regime.items())
                    print(f"[Backtest] Agent {agent.agent_id}: Per-regime fitness: {regime_str}")

                # Calculate weighted fitness if we have per-regime data
                # This prioritizes crash/sideways/bear performance over bull market gains
                base_fitness = metrics.get("fitness_score", 0.0)
                if fitness_by_regime:
                    weighted_fitness = self._calculate_weighted_fitness(fitness_by_regime, base_fitness)
                    weight_diff = weighted_fitness - base_fitness
                    if abs(weight_diff) > 1.0:  # Only log significant changes
                        print(
                            f"[Backtest] Agent {agent.agent_id}: Weighted fitness: {weighted_fitness:.1f} "
                            f"(base: {base_fitness:.1f}, delta: {weight_diff:+.1f})"
                        )
                    final_fitness = weighted_fitness
                else:
                    final_fitness = base_fitness

                # AGGREGATE 2D fitness matrix (regime x timeframe) for heatmap display
                fitness_matrix = {}
                for regime in unique_regimes:
                    regime_windows = [w for w in window_metrics if w["regime"] == regime]
                    unique_tfs = {w["timeframe"] for w in regime_windows}
                    fitness_matrix[regime] = {}
                    for tf in unique_tfs:
                        tf_windows = [w for w in regime_windows if w["timeframe"] == tf and w["trades"] > 0]
                        tf_trades = sum(w["trades"] for w in tf_windows)
                        if tf_trades >= 3:  # Lower threshold for matrix cells
                            tf_total = sum(w["trades"] for w in tf_windows)
                            fitness_matrix[regime][tf] = round(
                                sum(w["fitness"] * w["trades"] for w in tf_windows) / tf_total, 1
                            )

                # Update agent in DB
                agent.fitness_score = final_fitness
                agent.sharpe_ratio = metrics.get("sharpe_ratio")
                agent.sortino_ratio = metrics.get("sortino_ratio")
                agent.calmar_ratio = metrics.get("calmar_ratio")
                agent.max_drawdown_pct = metrics.get("max_drawdown_pct", 0.0)
                agent.annualized_roi_pct = metrics.get("annualized_roi_pct", 0.0)
                agent.win_rate = metrics.get("win_rate")
                agent.total_trades = metrics.get("total_trades", 0)
                agent.winning_trades = metrics.get("winning_trades", 0)
                agent.total_pnl = metrics.get("total_pnl", 0.0)
                agent.fitness_by_regime = fitness_by_regime  # Store per-regime breakdown
                agent.fitness_matrix = fitness_matrix  # Store 2D matrix for heatmap
                agent.backtest_count = (agent.backtest_count or 0) + 1
                agent.last_backtest_at = datetime.utcnow()

                session.add(agent)
                metrics["fitness_by_regime"] = fitness_by_regime  # Include in results
                results[agent.agent_id] = metrics

            except Exception as e:
                # Rollback to savepoint so session stays usable for next agent
                with contextlib.suppress(Exception):
                    await session.execute(text("ROLLBACK TO SAVEPOINT agent_backtest"))

                print(f"[Backtest] ERROR for agent {agent.agent_id}: {type(e).__name__}: {e}")
                results[agent.agent_id] = {"error": str(e), "error_type": type(e).__name__}
                continue

        await session.commit()
        return results

    def _calculate_metrics(self, trades: list, benchmark_pct: float = 0.0) -> dict:
        """Calculate performance metrics from trades, relative to benchmark."""
        if not trades:
            return {
                "total_trades": 0,
                "fitness_score": 0.0,
                "sharpe_ratio": None,
                "sortino_ratio": None,
                "calmar_ratio": None,
                "max_drawdown_pct": 0.0,
                "annualized_roi_pct": 0.0,
                "win_rate": None,
                "total_pnl": 0.0,
                "avg_trade_pct": 0.0,
            }

        # Calculate basic stats
        total_trades = len(trades)
        wins = sum(1 for t in trades if t.pnl_pct is not None and t.pnl_pct > 0)
        win_rate = wins / total_trades if total_trades > 0 else 0

        # Calculate PnL - Filtering non-finite and Null values to ensure numerical stability
        import math

        finite_trades = [t for t in trades if t.pnl_pct is not None and math.isfinite(t.pnl_pct)]
        if len(finite_trades) < len(trades):
            print(f"[WARNING] Filtered {len(trades) - len(finite_trades)} invalid trades (Inf/NaN/Null) for stability")

        total_pnl = sum(t.pnl_pct for t in finite_trades)
        avg_pnl = total_pnl / len(finite_trades) if finite_trades else 0

        # Calculate returns for Sharpe/Sortino using Metrics engine (QuantStats-backed)
        from Fast_Swarm.Metrics.metrics_engine import (
            calculate_calmar,
            calculate_max_drawdown,
            calculate_sharpe,
            calculate_sortino,
        )

        returns = [t.pnl_pct for t in finite_trades]
        # Metrics engine expects decimal returns (0.025 = 2.5%), not percentages
        returns_decimal = [r / 100.0 for r in returns]

        sharpe = calculate_sharpe(returns_decimal) if len(returns) > 1 else None
        sortino = calculate_sortino(returns_decimal) if len(returns) > 1 else None
        max_dd = calculate_max_drawdown(returns_decimal) * 100  # Back to percentage for storage
        calmar = calculate_calmar(returns_decimal)
        annualized_roi = total_pnl  # Used in fallback fitness and stats output

        # Fitness score using the proper 100-point model from fitness_service.py
        # Includes: EV gate, EV multiplier, Sortino, Drawdown, Alpha, etc.
        try:
            trade_data_list = [
                TradeData(
                    pnl=t.pnl_pct,  # Use pnl_pct as pnl for now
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
                fitness_result = calculate_fitness(trade_data_list, benchmark_pct=benchmark_pct)
                fitness = fitness_result.fitness_score
            else:
                fitness = 0.0
        except Exception as e:
            # Fallback to simple calculation if fitness_service fails
            print(f"[Backtest] fitness_service error: {e}, using fallback")
            fitness = (
                (sharpe * 10 if sharpe else 0) + (win_rate * 50) + (annualized_roi / 100 * 20) - (max_dd / 100 * 10)
            )
            fitness = max(0.0, min(100.0, fitness))

        return {
            "total_trades": total_trades,
            "fitness_score": fitness,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "calmar_ratio": calmar,
            "max_drawdown_pct": max_dd,
            "annualized_roi_pct": annualized_roi,
            "win_rate": win_rate,
            "total_pnl": total_pnl,
            "avg_trade_pct": avg_pnl,
        }

    def _calculate_weighted_fitness(self, fitness_by_regime: dict[str, dict], fallback_fitness: float = 0.0) -> float:
        """
        Calculate weighted average fitness using regime importance coefficients.

        Harder market conditions (crash, sideways, bear) get higher weights because:
        - An agent that survives a crash is more valuable than one that profits in a bull
        - Sideways markets are where most trading happens - consistency matters
        - Bear markets require actual skill, not just momentum riding

        DR 2026-04-07: weighting math extracted to ``Metrics.regime_weights`` so
        the spawn-time pattern selector and the agent fitness aggregator share a
        single source of truth for REGIME_WEIGHTS. The behavior of this method
        is unchanged — same coefficients, same dict-vs-flat handling, same
        [0, 100] clamp.
        """
        from Fast_Swarm.Metrics.regime_weights import regime_weighted_fitness

        return regime_weighted_fitness(fitness_by_regime, fallback=fallback_fitness)

    async def backtest_agent_on_windows(
        self,
        session: AsyncSession,
        agent,
        windows: list[dict],
        preloaded_candles: dict | None = None,
    ) -> dict:
        """
        Test a single agent on pre-loaded windows (used by orchestrator).

        This is called by the orchestrator to test agents one at a time
        on windows that have already been loaded. This avoids loading
        candle data multiple times.

        Args:
            session: Database session
            agent: Agent model object
            windows: List of window dicts with asset/timeframe/start_ts/end_ts
            preloaded_candles: Dict of (symbol, timeframe, start_ts) -> DataFrame

        Returns:
            Dict with test results
        """
        import time

        from ...Patterns.Models.pattern_models import Pattern

        agent_start = time.time()
        aid = agent.agent_id
        aname = agent.name or aid[:8]  # Use name if available, else short ID

        # Extract agent's patterns using hydrate-once pattern:
        # - Embedded patterns (have entry_conditions) → use directly, no DB query
        # - Reference IDs (strings) → query only those IDs, then persist back to agent
        agent_patterns = []
        reference_ids = []  # Pattern IDs that need DB lookup
        assigned = agent.assigned_patterns or {}

        # First pass: collect embedded patterns and reference IDs
        if isinstance(assigned, dict):
            base_patterns = assigned.get("base", [])
            for p in base_patterns:
                if isinstance(p, str):
                    reference_ids.append(p)
                elif isinstance(p, dict):
                    if p.get("entry_conditions") and p.get("exit_conditions"):
                        agent_patterns.append(p)
                    else:
                        # Dict but missing conditions - treat as reference
                        pid = p.get("pattern_id", p.get("id", ""))
                        if pid:
                            reference_ids.append(pid)
        elif isinstance(assigned, list):
            for item in assigned:
                if isinstance(item, str):
                    reference_ids.append(item)

        # Second pass: hydrate reference IDs (only query what we need)
        if reference_ids:
            pattern_result = await session.exec(select(Pattern).where(Pattern.pattern_id.in_(reference_ids)))
            fetched_patterns = pattern_result.all()

            for p in fetched_patterns:
                hydrated = {
                    "pattern_id": p.pattern_id,
                    "name": p.name,
                    "entry_conditions": p.entry_conditions,
                    "exit_conditions": p.exit_conditions,
                }
                agent_patterns.append(hydrated)

            # Mark that we need to persist hydrated patterns (defer session.add to avoid flush conflicts)
            patterns_were_hydrated = len(fetched_patterns) > 0
            if patterns_were_hydrated:
                agent.assigned_patterns = {"base": agent_patterns}
                print(f"[AgentTest] {aname}: Hydrated {len(fetched_patterns)} pattern refs → embedded")

        if not agent_patterns:
            print(f"[AgentTest] {aid[:8]}: No valid patterns, skipping")
            return {"agent_id": aid, "error": "No valid patterns"}

        # Create backtest config from agent traits
        traits_dict = agent.traits if isinstance(agent.traits, dict) else agent.traits.__dict__

        from dataclasses import fields as dataclass_fields

        known_fields = {f.name for f in dataclass_fields(AgentTraits)}
        filtered_traits = {k: v for k, v in traits_dict.items() if k in known_fields}

        agent_traits = AgentTraits(**filtered_traits)
        config = BacktestConfig.from_traits(agent_traits)

        # Build pattern dict for engine
        pattern_dict = {p["pattern_id"]: p for p in agent_patterns}

        # Create AgentRecord for the backtest engine
        agent_record = AgentRecord(
            agent_id=agent.agent_id,
            agent_name=agent.name,
            generation=agent.generation,
            traits=traits_dict,
            pattern_ids=[p["pattern_id"] for p in agent_patterns],
            pattern_weights=agent.pattern_weights or {},
            trading_philosophy=agent.trading_philosophy or "",
        )

        # Create backtest engine with preloaded candles
        engine = LocalBacktestEngine(
            loader=self.loader,
            config=config,
            patterns=pattern_dict,
            ai_zone_mode=AIZoneMode.LLM,
            preloaded_candles=preloaded_candles,
        )

        # Run backtest for each window
        all_trades = []
        window_metrics = []

        for window in windows:
            window_tf = window.get("timeframe", "1h")
            dataset = {
                "assets": [window["asset"]],
                "timeframe": window_tf,
                "start_ts": window["start_ts"],
                "end_ts": window["end_ts"],
            }
            window_trades = engine.run(agent=agent_record, dataset=dataset)
            all_trades.extend(window_trades)

            # Calculate benchmark (buy-and-hold return) + canonical regime for
            # this window via the shared helpers (same taxonomy as backtest_agents).
            cache_key = f"{window['asset']}_{window_tf}"
            wdf = preloaded_candles.get(cache_key) if preloaded_candles else None
            benchmark_pct = compute_window_benchmark_pct(wdf, window["start_ts"], window["end_ts"])
            regime = classify_window_regime(benchmark_pct)

            w_metrics = self._calculate_metrics(window_trades, benchmark_pct=benchmark_pct)
            window_roi = w_metrics.get("annualized_roi_pct", 0.0)
            window_metrics.append(
                {
                    "regime": regime,
                    "timeframe": window_tf,
                    "trades": len(window_trades),
                    "fitness": w_metrics.get("fitness_score", 0.0),
                    "sortino": w_metrics.get("sortino_ratio"),
                    "win_rate": w_metrics.get("win_rate"),
                    "roi": window_roi,
                    "pnl": w_metrics.get("total_pnl", 0.0),
                    # P1: run-tracking fields for agent_backtest_runs (one row per
                    # agent-window). alpha = window pnl% - buy&hold% (excess return).
                    "asset": window["asset"],
                    "start_ts": window["start_ts"],
                    "end_ts": window["end_ts"],
                    "benchmark": benchmark_pct,
                    "alpha": window_roi - benchmark_pct,
                    "sharpe": w_metrics.get("sharpe_ratio"),
                    "calmar": w_metrics.get("calmar_ratio"),
                    "max_drawdown_pct": w_metrics.get("max_drawdown_pct"),
                }
            )

        agent_elapsed = time.time() - agent_start

        # Aggregate metrics
        total_trades = sum(w["trades"] for w in window_metrics)
        total_pnl = sum(w["pnl"] for w in window_metrics)
        total_winning_trades = sum(1 for t in all_trades if t.pnl_pct > 0)

        valid_windows = [w for w in window_metrics if w["trades"] > 0]
        if valid_windows:
            total_w = sum(w["trades"] for w in valid_windows)
            avg_fitness = sum(w["fitness"] * w["trades"] for w in valid_windows) / total_w
            avg_win_rate = sum((w["win_rate"] or 0) * w["trades"] for w in valid_windows) / total_w
            sortino_windows = [w for w in valid_windows if w["sortino"] is not None]
            avg_sortino = sum(w["sortino"] for w in sortino_windows) / len(sortino_windows) if sortino_windows else None
        else:
            avg_fitness = 0.0
            avg_win_rate = None
            avg_sortino = None

        # P1: record per-window run-tracking rows in agent_backtest_runs (the
        # per-agent per-symbol alpha ledger). Guarded: a recording failure must
        # never block agent scoring (mirrors the Phase 2 pattern-run pattern).
        try:
            run_rows = build_agent_run_rows(aid, window_metrics)
            if run_rows:
                await session.execute(text(_AGENT_RUN_UPSERT_SQL), run_rows)
        except Exception as e:
            print(f"[Backtest] agent_backtest_runs upsert error for {aid}: {type(e).__name__}: {e}")

        # P3+P4: persist canonical per-regime fitness here too (previously this
        # orchestrator path wrote only the scalar, leaving fitness_by_regime
        # stale at whatever an older run set -> live agents kept "random" keys).
        # Build it the SAME way as backtest_agents and weight the scalar
        # identically, so both paths are fully consistent.
        fitness_by_regime = build_fitness_by_regime(window_metrics)

        # Update agent in DB (agent is already tracked, no need to add)
        # Convert to proper types to avoid Decimal + float errors
        from decimal import Decimal

        if fitness_by_regime:
            agent.fitness_by_regime = fitness_by_regime
            agent.fitness_score = float(self._calculate_weighted_fitness(fitness_by_regime, float(avg_fitness or 0.0)))
        else:
            agent.fitness_score = float(avg_fitness) if avg_fitness else 0.0
        agent.sortino_ratio = float(avg_sortino) if avg_sortino else None
        agent.win_rate = float(avg_win_rate) if avg_win_rate else None
        agent.total_trades = int(agent.total_trades or 0) + int(total_trades)
        agent.winning_trades = int(agent.winning_trades or 0) + int(total_winning_trades)
        agent.total_pnl = Decimal(str(float(agent.total_pnl or 0) + float(total_pnl)))
        agent.backtest_count = int(agent.backtest_count or 0) + 1
        agent.last_backtest_at = datetime.utcnow()
        # Note: agent is already tracked by session from the initial query
        # Calling session.add() during autoflush causes warnings

        # MEMORY CREATION: Create memories from significant trade outcomes
        # Use no_autoflush to prevent SQLAlchemy warnings about session.add() during flush
        if all_trades and total_trades >= 5:
            try:
                from .memory_integration_service import (
                    create_memories_from_trades,
                    maybe_trigger_memory_review,
                )

                # Create memories from aggregate results (not per-window to avoid spam)
                aggregate_trades = [
                    {
                        "pnl_pct": getattr(t, "pnl_pct", 0),
                        "pattern_id": getattr(t, "pattern_id", "unknown"),
                        "trade_id": getattr(t, "trade_id", ""),
                    }
                    for t in all_trades
                ]
                # Use dominant regime from window metrics
                dominant_regime = (
                    max(window_metrics, key=lambda w: w["trades"])["regime"] if window_metrics else "random"
                )
                dominant_tf = max(window_metrics, key=lambda w: w["trades"])["timeframe"] if window_metrics else "1h"

                # Use no_autoflush context to prevent session.add() during flush warnings
                async with session.no_autoflush:
                    await create_memories_from_trades(
                        session=session,
                        agent_id=aid,
                        trades=aggregate_trades,
                        regime=dominant_regime,
                        timeframe=dominant_tf,
                    )

                    # Check if memory review should be triggered (every 50 backtests)
                    await maybe_trigger_memory_review(
                        session=session,
                        agent_id=aid,
                        backtest_count=agent.backtest_count,
                    )
            except Exception as e:
                print(f"[AgentTest] Memory creation failed for {aid[:8]}: {e}")

        print(
            f"[AgentTest] {aid[:8]}: fitness={avg_fitness:.1f}, trades={total_trades}, windows={len(windows)} ({agent_elapsed:.1f}s)"
        )

        return {
            "agent_id": aid,
            "fitness": avg_fitness,
            "total_trades": total_trades,
            "windows_tested": len(windows),
        }
