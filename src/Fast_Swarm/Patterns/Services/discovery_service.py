"""
Pattern Discovery Service - Priority queue-based pattern testing.

This service implements the complete pattern testing flow:
1. Priority Queue: HIGH (fast-track) → NORMAL (active) → LOW (deprioritized)
2. Batch Backtest: Uses pre-generated window pool (15K+ windows at startup)
3. Fitness Calculation: V2 Signed Risk formula (no EV gate)
4. Tier Promotion: TIER 3 (untested) → TIER 2 (proven) → TIER 1 (elite)

Utilities are now local to Fast_Swarm (no external path dependencies).
"""

# Import local utilities (ported from Coinswarm-1/local-utilities)
import contextlib

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.local_agents.backtest.windows import get_windows_for_symbol, is_initialized
from Fast_Swarm.utilities import (
    PatternDiscoveryScheduler,
    backtest_pattern_on_windows,
    get_prioritized_patterns,
    update_priority_after_backtest,
)

from ..Models.pattern_models import Pattern


# DR 2026-04-08: ported from the dead Patterns/Services/backtest_service.py
# REGIME_WEIGHTS map. Used by the new regime-aware aggregator below to
# compute Pattern.fitness_score as a weighted combine of per-regime fitness.
# Crash/sideways/bear are weighted higher than bull because the user wants
# patterns that survive adverse regimes to dominate ranking. The random_*
# entries all default to 1.0 so the immediate behavior on the live
# random_{timeframe} labels is equal-weight per timeframe — a clean
# improvement over the previous flat-mean aggregation. Real market regime
# labels (crash/bull/bear/etc) are not yet produced by the live window pool
# but the weights are already in place for when they are.
REGIME_WEIGHTS: dict[str, float] = {
    # Synthetic timeframe regimes — all equal-weight
    "random_1m": 1.0,
    "random_5m": 1.0,
    "random_15m": 1.0,
    "random_1h": 1.0,
    "random_4h": 1.0,
    "random_1d": 1.0,
    # Real market regimes (when window classification lands)
    "bull": 0.5,
    "bear": 2.0,
    "crash": 3.0,
    "sideways": 2.5,
    "blowoff": 1.5,
    "recovery": 1.5,
    "volatile": 2.0,
    "winter": 2.0,
    "transition": 1.5,
}


def _calculate_weighted_fitness(
    fitness_by_regime: dict[str, dict],
    fallback_fitness: float = 0.0,
) -> float:
    """
    Compute the regime-weighted overall fitness from a per-regime breakdown.

    Each regime contributes its average fitness times its weight from
    REGIME_WEIGHTS (default 1.0 for unknown regimes). The result is
    clamped to 0..100 to match the rest of the fitness scoring contract.

    Ported verbatim from the dead Patterns/Services/backtest_service.py
    so the math stays consistent if anything else ever consumes
    Pattern.fitness_score downstream.
    """
    if not fitness_by_regime:
        return fallback_fitness

    weighted_sum = 0.0
    total_weight = 0.0
    for regime, data in fitness_by_regime.items():
        if not isinstance(data, dict) or "fitness" not in data:
            continue
        regime_fitness = float(data["fitness"])
        weight = REGIME_WEIGHTS.get(regime, 1.0)
        weighted_sum += regime_fitness * weight
        total_weight += weight

    if total_weight == 0:
        return fallback_fitness

    return max(0.0, min(100.0, weighted_sum / total_weight))


class PatternTestContext:
    """
    Shared context for pattern testing — created once, reused across all patterns.

    Holds the loader, config, traits, and pre-computed benchmarks.
    No database interaction after construction.
    """

    def __init__(self, preloaded_candles=None, benchmarks: dict | None = None):
        from Fast_Swarm.local_agents.backtest.data import OHLCVLoader
        from Fast_Swarm.local_agents.backtest.engine import BacktestConfig
        from Fast_Swarm.local_agents.core.traits import AgentTraits

        self.loader = OHLCVLoader()
        self.traits = AgentTraits()
        self.traits.min_threshold = 0.0  # No decision zone for pattern tests
        self.traits.ai_threshold = 0.0
        self.config = BacktestConfig.from_traits(self.traits)
        self.traits_dict = self.traits.__dict__
        self.preloaded_candles = preloaded_candles
        self.benchmarks = benchmarks or {}  # {(asset, timeframe, start_ts): float}


def _compute_pattern_on_windows(
    pattern_dict: dict,
    windows: list[dict],
    ctx: PatternTestContext,
) -> dict:
    """
    Pure computation: run one pattern against all windows.

    No database interaction. Uses shared context (loader, config, candles).
    Returns dict with aggregated metrics + collected trade records.
    """
    import json

    from Fast_Swarm.local_agents.backtest.engine import LocalBacktestEngine
    from Fast_Swarm.local_agents.core.state import AgentRecord
    from Fast_Swarm.utilities.pattern_backtest import calculate_metrics_for_trades

    pattern_id = pattern_dict.get("pattern_id", "unknown")
    entry_str = pattern_dict.get("entry_conditions", "[]")
    exit_str = pattern_dict.get("exit_conditions", "{}")

    entry_conditions = json.loads(entry_str) if isinstance(entry_str, str) else entry_str
    exit_config = json.loads(exit_str) if isinstance(exit_str, str) else exit_str

    if not entry_conditions:
        return {"pattern_id": pattern_id, "total_trades": 0, "windows_tested": 0, "runs": len(windows), "trades": []}

    # Create engine once for this pattern (reused across windows)
    engine_patterns = {
        pattern_id: {
            "pattern_id": pattern_id,
            "entry_conditions": entry_conditions,
            "exit_conditions": exit_config,
        }
    }

    test_agent = AgentRecord(
        agent_id=f"pattern_test_{pattern_id}",
        agent_name=f"Test_{pattern_id[:20]}",
        traits=ctx.traits_dict,
        pattern_ids=[pattern_id],
        pattern_weights={pattern_id: 1.0},
    )

    engine = LocalBacktestEngine(
        loader=ctx.loader,
        config=ctx.config,
        patterns=engine_patterns,
        preloaded_candles=ctx.preloaded_candles,
    )

    all_metrics = []
    all_trades = []

    for window in windows:
        try:
            asset = window.get("asset", "BTC")
            timeframe = window.get("timeframe", "1h")

            trades = engine.run(
                agent=test_agent,
                dataset={
                    "assets": [asset],
                    "timeframe": timeframe,
                    "start_ts": window["start_ts"],
                    "end_ts": window["end_ts"],
                },
            )

            # Get benchmark for this window (buy-and-hold return)
            benchmark_key = (asset, timeframe, window["start_ts"])
            benchmark = ctx.benchmarks.get(benchmark_key, None)

            if not trades:
                # Pattern didn't trade = held cash = 0% return
                # Alpha = 0% - benchmark (credit for avoiding crashes, penalty for missing rallies)
                if benchmark is not None:
                    sit_out_alpha = -benchmark  # Positive when market dropped, negative when it rallied
                    # Fitness for sitting out: based on alpha only (no trades to evaluate risk metrics)
                    # Capped alpha contribution: 40% weight in fitness formula
                    sit_out_fitness = max(0, min(100, (min(100, max(-100, sit_out_alpha)) / 100) * 40))
                    all_metrics.append(
                        {
                            "pattern_id": pattern_id,
                            "asset": asset,
                            "timeframe": timeframe,
                            "regime": window.get("regime", "random"),
                            "total_trades": 0,
                            "fitness_score": sit_out_fitness,
                            "alpha_pct": sit_out_alpha,
                            "total_pnl_pct": 0,
                            "win_rate": 0,
                            "sortino_ratio": 0,
                            "sharpe_ratio": 0,
                            "max_drawdown_pct": 0,
                            "calmar_ratio": 0,
                            "expectancy_pct": 0,
                            # DR 2026-04-08: flag sit-out records so the
                            # downstream aggregator can exclude them from
                            # the run counter. Without this, sit-outs
                            # inflate total_runs and accelerate tier
                            # promotion (and cull eligibility) for patterns
                            # that haven't actually been tested. The fitness
                            # contribution is still kept (alpha-based credit
                            # for crash avoidance is intentional).
                            "sit_out": True,
                        }
                    )
                continue

            all_trades.extend(trades)
            trade_dicts = [{"pnl_pct": t.pnl_pct} for t in trades if hasattr(t, "pnl_pct")]
            if not trade_dicts:
                continue

            metrics = calculate_metrics_for_trades(
                trade_dicts,
                benchmark_return_pct=benchmark or 0.0,
                window_name=window.get("name", "unknown"),
                window_days=window.get("days", 0),
            )
            metrics["pattern_id"] = pattern_id
            metrics["asset"] = asset
            metrics["timeframe"] = timeframe
            metrics["regime"] = window.get("regime", "random")
            all_metrics.append(metrics)

        except Exception as e:
            print(f"[PatternTest] Window error for {pattern_id[:8]}: {e}")

    if not all_metrics:
        return {
            "pattern_id": pattern_id,
            "total_trades": 0,
            "windows_tested": 0,
            "runs": len(windows),
            "trades": all_trades,
        }

    # Aggregate across windows.
    # DR 2026-04-08: regime-aware aggregation. Windows are bucketed by their
    # `regime` field (currently `random_{timeframe}`, eventually real market
    # regimes), each bucket gets its own per-regime stats, and the overall
    # `fitness` is a regime-weighted combine via _calculate_weighted_fitness.
    # Previously this was a flat mean across all windows, which discarded
    # the regime structure entirely and made Pattern.fitness_by_regime
    # always empty downstream. Now `fitness_by_regime` is populated and
    # `pattern_service.py jsonb_each(fitness_by_regime)` queries return
    # real data for the first time.
    #
    # Sit-out records (sit_out=True) still contribute their alpha credit
    # to per-regime fitness AND to the trade-aggregated stats (so
    # crash-avoidance behavior keeps its reward) but they don't count
    # toward `runs` (priority queue counter) — see Step 8.
    n = len(all_metrics)
    non_sitout_runs = sum(1 for r in all_metrics if not r.get("sit_out"))

    # Group metrics by regime
    by_regime: dict[str, list[dict]] = {}
    for m in all_metrics:
        regime = m.get("regime", "random")
        by_regime.setdefault(regime, []).append(m)

    fitness_by_regime: dict[str, dict] = {}
    best_regime: str | None = None
    best_regime_fitness: float = -1.0  # so a 0-fitness regime can still win
    for regime, regime_metrics in by_regime.items():
        if not regime_metrics:
            continue
        rn = len(regime_metrics)
        avg_fitness = sum(r.get("fitness_score", 0) or 0 for r in regime_metrics) / rn
        regime_total_trades = sum(r.get("total_trades", 0) or 0 for r in regime_metrics)
        avg_win_rate = sum(r.get("win_rate", 0) or 0 for r in regime_metrics) / rn
        sortino_vals = [r.get("sortino_ratio") for r in regime_metrics if r.get("sortino_ratio") is not None]
        avg_sortino = sum(sortino_vals) / len(sortino_vals) if sortino_vals else None
        sharpe_vals = [r.get("sharpe_ratio") for r in regime_metrics if r.get("sharpe_ratio") is not None]
        avg_sharpe = sum(sharpe_vals) / len(sharpe_vals) if sharpe_vals else None
        calmar_vals = [r.get("calmar_ratio") for r in regime_metrics if r.get("calmar_ratio") is not None]
        avg_calmar = sum(calmar_vals) / len(calmar_vals) if calmar_vals else None
        max_dd_vals = [r.get("max_drawdown_pct", 0) or 0 for r in regime_metrics]
        worst_dd = max(max_dd_vals) if max_dd_vals else 0.0

        fitness_by_regime[regime] = {
            "fitness": round(avg_fitness, 2),
            "trades": regime_total_trades,
            "win_rate": round(avg_win_rate, 4),
            "sortino": round(avg_sortino, 3) if avg_sortino is not None else None,
            "sharpe": round(avg_sharpe, 3) if avg_sharpe is not None else None,
            "calmar": round(avg_calmar, 3) if avg_calmar is not None else None,
            "max_drawdown": round(worst_dd, 2),
            "windows_tested": rn,
        }

        if avg_fitness > best_regime_fitness:
            best_regime_fitness = avg_fitness
            best_regime = regime

    overall_fitness = _calculate_weighted_fitness(fitness_by_regime, fallback_fitness=0.0)

    return {
        "pattern_id": pattern_id,
        "fitness": overall_fitness,  # was: flat mean of fitness_score
        "fitness_by_regime": fitness_by_regime,
        "best_regime": best_regime,
        "best_regime_fitness": round(max(0.0, best_regime_fitness), 2),
        "total_trades": sum(r.get("total_trades", 0) for r in all_metrics),
        "windows_tested": n,
        "runs": non_sitout_runs,  # sit-outs no longer inflate total_runs
        "win_rate": sum(r.get("win_rate", 0) for r in all_metrics) / n,
        "alpha_pct": sum(r.get("alpha_pct", 0) for r in all_metrics) / n,
        "sortino_ratio": sum(r.get("sortino_ratio", 0) for r in all_metrics) / n,
        "max_drawdown_pct": sum(r.get("max_drawdown_pct", 0) for r in all_metrics) / n,
        "total_roi_pct": sum(r.get("total_pnl_pct", 0) for r in all_metrics),
        "sharpe_ratio": sum(r.get("sharpe_ratio", 0) for r in all_metrics) / n,
        "calmar_ratio": sum(r.get("calmar_ratio", 0) for r in all_metrics) / n,
        "expectancy_pct": sum(r.get("expectancy_pct", 0) for r in all_metrics) / n,
        "trades": all_trades,  # Raw trade records for batch persistence
    }


def _apply_result_to_pattern(pattern, result: dict):
    """Apply computed metrics to a pattern model object (no DB write)."""
    from datetime import datetime

    if result.get("total_trades", 0) > 0:
        new_fitness = result.get("fitness")
        pattern.fitness_score = new_fitness
        pattern.total_trades = (pattern.total_trades or 0) + result.get("total_trades", 0)
        pattern.win_rate = result.get("win_rate")
        pattern.alpha_pct = result.get("alpha_pct")
        pattern.sortino_ratio = result.get("sortino_ratio")
        pattern.max_drawdown_pct = result.get("max_drawdown_pct")
        pattern.total_roi_pct = result.get("total_roi_pct")
        if result.get("sharpe_ratio"):
            pattern.sharpe_ratio = result["sharpe_ratio"]
        if result.get("calmar_ratio"):
            pattern.calmar_ratio = result["calmar_ratio"]
        if result.get("expectancy_pct"):
            pattern.expectancy_pct = result["expectancy_pct"]
        # DR 2026-04-08: maintain peak_fitness so detect_decay has a real
        # high-water mark to compare against (Step 12 / migration 008).
        if new_fitness is not None:
            current_peak = pattern.peak_fitness or 0.0
            if float(new_fitness) > float(current_peak):
                pattern.peak_fitness = float(new_fitness)

    # DR 2026-04-08: write the regime breakdown into the model so
    # downstream consumers (pattern_service.py jsonb_each, dashboards,
    # decay detection) finally see real per-regime data. Previously these
    # fields stayed at default ({}, None, None) for every pattern.
    if result.get("fitness_by_regime"):
        pattern.fitness_by_regime = result["fitness_by_regime"]
    if result.get("best_regime") is not None:
        pattern.best_regime = result["best_regime"]
    if result.get("best_regime_fitness") is not None:
        pattern.best_regime_fitness = float(result["best_regime_fitness"])

    pattern.total_runs = (pattern.total_runs or 0) + result.get("runs", 1)
    pattern.periods_tested = (pattern.periods_tested or 0) + result.get("runs", 1)
    pattern.last_backtest_at = datetime.utcnow()


class PatternDiscoveryService:
    """Service for pattern discovery and priority-based testing."""

    async def run_batch_backtest(
        self,
        session: AsyncSession,
        batch_size: int = 50,
        priority_filter: str | None = None,
    ) -> dict:
        """
        Run batch backtest using priority queue.

        This is the main entry point that:
        1. Gets patterns from priority queue
        2. Runs batch backtest (random windows)
        3. Updates fitness and priority
        4. Promotes patterns to higher tiers

        Args:
            session: Database session
            batch_size: Number of patterns to test
            priority_filter: "high", "normal", "low", or None (all)

        Returns:
            Dict with backtest results
        """
        # Get patterns from priority queue
        include_low = priority_filter == "low" or priority_filter is None
        patterns = await get_prioritized_patterns(
            session,
            limit=batch_size,
            include_low=include_low,
        )

        if not patterns:
            return {
                "patterns_tested": 0,
                "message": "No patterns in priority queue",
            }

        import time

        batch_start = time.time()
        print(f"[PatternBacktest] Testing {len(patterns)} patterns across 3 assets...")

        # Use pre-generated window pool (loaded at server startup)
        assets = ["BTC", "ETH", "SOL"]
        windows_per_asset = 10

        if not is_initialized():
            print("[PatternBacktest] ERROR: Window pool not initialized!")
            return {
                "patterns_tested": 0,
                "error": "Window pool not initialized - restart server",
            }

        # Grab windows from the pre-generated pool (instant, no DB queries)
        print(f"[PatternBacktest] Sampling {windows_per_asset} windows per asset from pool...")
        windows_by_asset = {}
        for asset in assets:
            # Convert Window objects to dicts for backtest_pattern_on_windows
            pool_windows = get_windows_for_symbol(asset, count=windows_per_asset)
            if pool_windows:
                windows_by_asset[asset] = [
                    {"start_ts": w.start_ts, "end_ts": w.end_ts, "symbol": w.symbol, "timeframe": w.timeframe}
                    for w in pool_windows
                ]
                print(f"[PatternBacktest]   {asset}: {len(pool_windows)} windows")
            else:
                print(f"[PatternBacktest]   {asset}: NO WINDOWS IN POOL")

        if not windows_by_asset:
            print("[PatternBacktest] ERROR: No windows in pool for any asset")
            return {
                "patterns_tested": 0,
                "error": "No windows in pool for target assets",
            }

        total_windows = sum(len(w) for w in windows_by_asset.values())
        print(f"[PatternBacktest] Ready: {total_windows} windows from pool")

        # Run batch backtest (V3-style random windows)
        results = {}
        tested = 0

        for idx, pattern in enumerate(patterns):
            pid = pattern.get("pattern_id")
            pattern_start = time.time()
            print(f"[PatternBacktest] [{idx + 1}/{len(patterns)}] Testing {pid[:16]}...", end=" ", flush=True)
            try:
                # Test on multiple assets using PRE-GENERATED windows
                # Each window already has its own timeframe from the pool
                all_results = []
                for asset, asset_windows in windows_by_asset.items():
                    for window in asset_windows:
                        try:
                            window_results = await backtest_pattern_on_windows(
                                session, pattern, [window], asset, window["timeframe"]
                            )
                            all_results.extend(window_results)
                        except Exception:
                            # Rollback so session stays usable for next window
                            with contextlib.suppress(Exception):
                                await session.rollback()

                pattern_elapsed = time.time() - pattern_start
                if all_results:
                    # Aggregate results
                    avg_fitness = sum(r.get("fitness_score", 0) for r in all_results) / len(all_results)
                    total_trades = sum(r.get("total_trades", 0) for r in all_results)

                    results[pid] = {
                        "fitness": avg_fitness,
                        "total_trades": total_trades,
                        "windows_tested": len(all_results),
                    }

                    # Update priority
                    await update_priority_after_backtest(
                        session,
                        pid,
                        new_runs=(pattern.get("total_runs") or 0) + len(all_results),
                        new_periods_tested=(pattern.get("periods_tested") or 0) + len(all_results),
                        new_fitness=avg_fitness,
                    )
                    tested += 1
                    print(
                        f"fitness={avg_fitness:.1f}, trades={total_trades}, windows={len(all_results)} ({pattern_elapsed:.1f}s)"
                    )
                else:
                    print(f"0 trades, 0 windows ({pattern_elapsed:.1f}s)")
                    results[pid] = {"total_trades": 0, "windows_tested": 0}

            except Exception as e:
                print(f"ERROR: {e}")
                with contextlib.suppress(Exception):
                    await session.rollback()
                results[pid] = {"error": str(e)}

        # Check for tier promotions
        batch_elapsed = time.time() - batch_start
        print("[PatternBacktest] Checking tier promotions...")
        promotions = await self._check_tier_promotions(session)

        print(f"[PatternBacktest] DONE: {tested}/{len(patterns)} patterns tested in {batch_elapsed:.1f}s")
        if promotions:
            print(f"[PatternBacktest] Tier promotions: {promotions}")

        return {
            "patterns_tested": tested,
            "total_patterns": len(patterns),
            "tier_promotions": promotions,
            "results": results,
        }

    async def run_discovery_cycle(
        self,
        session: AsyncSession,
    ) -> dict:
        """
        Run pattern discovery cycle (creates new patterns).

        Uses PatternDiscoveryScheduler to:
        1. Load chaos trades from PostgreSQL
        2. RandomForest extracts top 20 features
        3. LLM generates patterns
        4. Inserts with status='untested', origin='automated_discovery'

        Returns:
            Dict with discovery results
        """
        scheduler = PatternDiscoveryScheduler(interval_hours=6)
        result = await scheduler.run_discovery_cycle(session)

        return result.to_dict()

    async def _check_tier_promotions(self, session: AsyncSession) -> dict:
        """
        Check for patterns that should be promoted OR demoted between tiers.

        Tier System:
        - TIER 3 (Untested / Weak): fitness < 40
        - TIER 2 (Proven):          fitness 40 - 79
        - TIER 1 (Elite):           fitness >= 80

        2026-04-08: previously this method only PROMOTED. Patterns whose
        fitness later dropped below their tier threshold stayed at the
        elevated tier forever — found 3 Tier-1 patterns with fitness < 80
        during the live verification. Now also demotes when fitness drops.

        DR 2026-04-08: replaced the O(N) Python loop with a single SQL
        UPDATE that promotes AND demotes in one round-trip. The previous
        loop fetched every active pattern row, materialized them as ORM
        objects, did Python-side comparisons, and then issued one UPDATE
        per changed row. With ~700 active patterns this was a hot scan
        on every backtest batch. The CASE expression below is two
        COALESCE-friendly comparisons; postgres handles 100% of the
        work in one statement, returning the affected pattern_ids so
        the caller can still log per-tier counts.

        Returns:
            Dict with promotion AND demotion counts.
        """
        from sqlalchemy import text

        # Single SQL UPDATE: derive target_tier from fitness_score, only
        # update rows where it's actually different from the current tier.
        # RETURNING gives us the affected rows for per-tier counting.
        update_sql = text(
            """
            WITH updated AS (
                UPDATE patterns
                SET tier = CASE
                    WHEN COALESCE(fitness_score, 0) >= 80 THEN 1
                    WHEN COALESCE(fitness_score, 0) >= 40 THEN 2
                    ELSE 3
                END
                WHERE is_active
                  AND tier IS DISTINCT FROM CASE
                    WHEN COALESCE(fitness_score, 0) >= 80 THEN 1
                    WHEN COALESCE(fitness_score, 0) >= 40 THEN 2
                    ELSE 3
                END
                RETURNING pattern_id, tier AS new_tier
            )
            SELECT new_tier, count(*) FROM updated GROUP BY new_tier
            """
        )
        result = await session.execute(update_sql)
        rows = result.fetchall()
        await session.commit()

        # Counts split into to_tier_N. We can't differentiate
        # promotions vs demotions without re-reading the previous tier
        # for each row (an extra query), so the report just shows the
        # destination tier counts. This matches the user-visible signal
        # — what matters is "how many patterns are now in each tier"
        # not "how many came from where".
        counts = {
            "to_tier_1": 0, "to_tier_2": 0, "to_tier_3": 0,
        }
        for row in rows:
            new_tier = int(row[0])
            count_val = int(row[1])
            counts[f"to_tier_{new_tier}"] = count_val

        return counts

    def compute_pattern_results(
        self,
        pattern,
        windows: list[dict],
        ctx: "PatternTestContext",
    ) -> dict:
        """
        Pure computation: test a pattern on windows, return results.

        No database interaction. Uses shared PatternTestContext.

        Args:
            pattern: Pattern model object (read-only)
            windows: List of window dicts
            ctx: Shared context with loader, config, benchmarks, candle cache

        Returns:
            Dict with computed metrics + raw trades (caller persists)
        """
        import time

        pattern_start = time.time()
        pid = pattern.pattern_id

        if windows:
            w = windows[0]
            window_summary = f"{w.get('asset', '?')}/{w.get('timeframe', '?')}"
            if len(windows) > 1:
                window_summary += f" (+{len(windows) - 1} more)"
            print(f"[PatternTest] {pid[:8]}: testing on {window_summary}...")

        pattern_dict = {
            "pattern_id": pattern.pattern_id,
            "entry_conditions": pattern.entry_conditions,
            "exit_conditions": pattern.exit_conditions,
        }

        result = _compute_pattern_on_windows(pattern_dict, windows, ctx)
        pattern_elapsed = time.time() - pattern_start

        trades = result.get("total_trades", 0)
        if trades > 0:
            window_info = ""
            if windows:
                w = windows[0]
                window_info = f"{w.get('asset', '?')}/{w.get('timeframe', '?')} ({w.get('regime', '?')})"
            print(
                f"[PatternTest] {pid[:8]}: "
                f"fitness={result.get('fitness', 0):.1f}, trades={trades}, "
                f"a={result.get('alpha_pct', 0):+.1f}%, sortino={result.get('sortino_ratio', 0):.2f}, "
                f"DD={result.get('max_drawdown_pct', 0):.1f}%, WR={result.get('win_rate', 0):.0f}%, "
                f"PnL={result.get('total_roi_pct', 0):+.1f}% | {window_info} ({pattern_elapsed:.1f}s)"
            )
        else:
            window_info = ""
            if windows:
                w = windows[0]
                window_info = f" | {w.get('asset', '?')}/{w.get('timeframe', '?')}"
            print(f"[PatternTest] {pid[:8]}: 0 trades, 0 windows{window_info} ({pattern_elapsed:.1f}s)")

        return result

    # Backward-compatible wrapper for non-orchestrator callers
    async def test_pattern_on_windows(self, session, pattern, windows, preloaded_candles=None):
        """Legacy wrapper that computes + persists in one call."""
        ctx = PatternTestContext(preloaded_candles=preloaded_candles)
        result = self.compute_pattern_results(pattern, windows, ctx)
        _apply_result_to_pattern(pattern, result)
        session.add(pattern)
        return result

    async def _run_in_thread(self, func, *args, **kwargs):
        """Run blocking function in thread pool."""
        import asyncio

        return await asyncio.to_thread(func, *args, **kwargs)
