"""
Pattern Cull Service - Remove underperforming patterns.

This service handles:
- Culling the bottom X% of patterns based on fitness
- Detecting pattern decay (alpha erosion over time)
- Adaptive cull rate that grows with population so the table self-bounds
"""

import os

from sqlalchemy import func
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import desc, select

from ..Models.pattern_models import Pattern

# ============================================================================
# Adaptive cull configuration
# ============================================================================
#
# The cull rate scales with population so the table self-bounds without
# annihilating early-stage populations. Anchor points define a piecewise
# linear curve:
#
#     (ADAPTIVE_CULL_FLOOR,         0%)             never cull below the floor
#     (ADAPTIVE_CULL_LOW_ANCHOR_POP, LOW_PCT)       gentle cull near the floor
#     (ADAPTIVE_CULL_HIGH_ANCHOR_POP, HIGH_PCT)     aggressive cull when crowded
#     (above HIGH_ANCHOR_POP)                       capped at HIGH_PCT
#
# Defaults match the user's spec: 0% at 150, 10% at 500, 30% at 1000, capped.
# All overridable via PATTERN_CULL_* env vars without a code change.
ADAPTIVE_CULL_FLOOR = int(os.getenv("PATTERN_CULL_FLOOR", "150"))
ADAPTIVE_CULL_LOW_ANCHOR_POP = int(os.getenv("PATTERN_CULL_LOW_POP", "500"))
ADAPTIVE_CULL_LOW_ANCHOR_PCT = float(os.getenv("PATTERN_CULL_LOW_PCT", "0.10"))
ADAPTIVE_CULL_HIGH_ANCHOR_POP = int(os.getenv("PATTERN_CULL_HIGH_POP", "1000"))
ADAPTIVE_CULL_HIGH_ANCHOR_PCT = float(os.getenv("PATTERN_CULL_HIGH_PCT", "0.30"))

# Eligibility floor: a pattern needs at least this many backtest runs to be
# considered for cull. New patterns from discovery channels start at 0 runs
# and would otherwise be wiped out before they ever got tested.
ADAPTIVE_CULL_MIN_RUNS = int(os.getenv("PATTERN_CULL_MIN_RUNS", "5"))

# Minimum lifetime trades before a pattern is eligible for culling.
# Patterns below this threshold may score well from crash sit-out windows
# but have never actually fired a signal — not comparable to traded patterns.
PATTERN_CULL_MIN_TRADES = int(os.getenv("PATTERN_CULL_MIN_TRADES", "20"))


def compute_adaptive_cull_percentile(total_active: int) -> float:
    """
    Compute the cull percentile for the current population size.

    Returns 0.0 when below the floor, otherwise piecewise-linearly
    interpolates between the anchor points and caps at HIGH_ANCHOR_PCT.
    """
    if total_active <= ADAPTIVE_CULL_FLOOR:
        return 0.0
    if total_active <= ADAPTIVE_CULL_LOW_ANCHOR_POP:
        # (FLOOR, 0%) → (LOW_POP, LOW_PCT)
        span_pop = ADAPTIVE_CULL_LOW_ANCHOR_POP - ADAPTIVE_CULL_FLOOR
        if span_pop <= 0:
            return ADAPTIVE_CULL_LOW_ANCHOR_PCT
        delta = total_active - ADAPTIVE_CULL_FLOOR
        return ADAPTIVE_CULL_LOW_ANCHOR_PCT * (delta / span_pop)
    if total_active <= ADAPTIVE_CULL_HIGH_ANCHOR_POP:
        # (LOW_POP, LOW_PCT) → (HIGH_POP, HIGH_PCT)
        span_pop = ADAPTIVE_CULL_HIGH_ANCHOR_POP - ADAPTIVE_CULL_LOW_ANCHOR_POP
        if span_pop <= 0:
            return ADAPTIVE_CULL_HIGH_ANCHOR_PCT
        span_pct = ADAPTIVE_CULL_HIGH_ANCHOR_PCT - ADAPTIVE_CULL_LOW_ANCHOR_PCT
        delta = total_active - ADAPTIVE_CULL_LOW_ANCHOR_POP
        return ADAPTIVE_CULL_LOW_ANCHOR_PCT + span_pct * (delta / span_pop)
    return ADAPTIVE_CULL_HIGH_ANCHOR_PCT


class PatternCullService:
    """Service for culling underperforming patterns."""

    async def cull_patterns(
        self,
        session: AsyncSession,
        cull_percentile: float = 0.3,
        min_population: int = 20,
        min_total_runs: int = 0,
        min_total_trades: int = 0,
    ) -> dict:
        """
        Cull the bottom X% of eligible patterns by fitness.

        Args:
            session: Database session
            cull_percentile: Bottom X% (of total active) to cull
            min_population: Floor below which we don't cull at all
            min_total_runs: Eligibility floor — patterns with fewer than
                this many backtest runs are immune from cull (so freshly
                discovered patterns get a chance to prove themselves)

        Returns:
            Dict with culled pattern IDs and stats
        """
        # Total active patterns drives the cull math (cull_percentile is
        # interpreted as a fraction of the *total active* count, not the
        # eligible-only subset, so the user's mental model of "30% at 1k"
        # holds even when many patterns are still under min_total_runs).
        total_result = await session.exec(
            select(Pattern).where(Pattern.is_active.is_(True)).order_by(desc(Pattern.fitness_score))
        )
        all_active = total_result.all()
        total_patterns = len(all_active)

        if total_patterns <= min_population:
            return {
                "culled_count": 0,
                "culled_ids": [],
                "remaining_count": total_patterns,
                "total_active": total_patterns,
                "eligible_for_cull": 0,
                "message": (f"Population ({total_patterns}) at or below minimum ({min_population}), skipping cull"),
            }

        # Subset eligible for cull: enough backtest runs to be judged.
        eligible = [
            p for p in all_active
            if (p.total_runs or 0) >= min_total_runs
            and (p.total_trades or 0) >= min_total_trades
        ]
        eligible_count = len(eligible)

        # Cull count is a fraction of total active (user spec), bounded by:
        # - what's actually eligible
        # - what we can remove without crossing the min_population floor
        target_cull = int(total_patterns * cull_percentile)
        max_removable = total_patterns - min_population
        cull_count = min(target_cull, max_removable, eligible_count)

        if cull_count <= 0:
            return {
                "culled_count": 0,
                "culled_ids": [],
                "remaining_count": total_patterns,
                "total_active": total_patterns,
                "eligible_for_cull": eligible_count,
                "message": (
                    f"Nothing to cull: target={target_cull}, eligible={eligible_count}, max_removable={max_removable}"
                ),
            }

        # Eligible is a subset of all_active (which is sorted by fitness desc),
        # so eligible is also sorted desc. The bottom slice is the cull set.
        patterns_to_cull = eligible[-cull_count:]
        culled_ids = []
        for pattern in patterns_to_cull:
            pattern.is_active = False
            session.add(pattern)
            culled_ids.append(pattern.pattern_id)

        await session.commit()

        # Threshold = the lowest fitness that survived. Patterns_to_cull is
        # sorted desc, so the LAST element is the lowest culled, and the
        # threshold to *survive* the cull is one above that (the lowest
        # value still in `eligible` minus the cut). The previous version
        # returned patterns_to_cull[0] which is the *highest* culled — i.e.
        # one below the survivor threshold, off-by-one in the wrong direction.
        survivor_threshold = None
        if cull_count < eligible_count:
            survivor_threshold = eligible[-cull_count - 1].fitness_score

        return {
            "culled_count": len(culled_ids),
            "culled_ids": culled_ids,
            "remaining_count": total_patterns - len(culled_ids),
            "total_active": total_patterns,
            "eligible_for_cull": eligible_count,
            "cull_percentile": cull_percentile,
            "min_total_runs": min_total_runs,
            "min_total_trades": min_total_trades,
            "lowest_culled_fitness": (patterns_to_cull[-1].fitness_score if patterns_to_cull else None),
            "lowest_survivor_fitness": survivor_threshold,
        }

    async def cull_patterns_adaptive(
        self,
        session: AsyncSession,
    ) -> dict:
        """
        Adaptive cull whose rate scales with population size.

        Counts active patterns, computes the cull percentile from the
        adaptive curve (see compute_adaptive_cull_percentile), then runs
        the underlying cull_patterns with the eligibility floor applied.
        """
        count_result = await session.execute(
            select(func.count()).select_from(Pattern).where(Pattern.is_active.is_(True))
        )
        total_active = int(count_result.scalar_one())

        cull_pct = compute_adaptive_cull_percentile(total_active)
        print(
            f"[PatternCull] Adaptive curve: total_active={total_active}, "
            f"cull_pct={cull_pct:.1%}, floor={ADAPTIVE_CULL_FLOOR}, "
            f"min_runs={ADAPTIVE_CULL_MIN_RUNS}"
        )

        if cull_pct <= 0:
            return {
                "culled_count": 0,
                "culled_ids": [],
                "remaining_count": total_active,
                "total_active": total_active,
                "cull_percentile": 0.0,
                "message": (f"Below adaptive floor ({ADAPTIVE_CULL_FLOOR}), skipping cull"),
            }

        return await self.cull_patterns(
            session=session,
            cull_percentile=cull_pct,
            min_population=ADAPTIVE_CULL_FLOOR,
            min_total_runs=ADAPTIVE_CULL_MIN_RUNS,
            min_total_trades=PATTERN_CULL_MIN_TRADES,
        )

    async def detect_decay(
        self,
        session: AsyncSession,
        fitness_drop_threshold: float = 20.0,
    ) -> dict:
        """
        Detect patterns with declining fitness (alpha erosion).

        DR 2026-04-08: rewritten to use the dedicated patterns.peak_fitness
        column (added by migration 008) instead of trying to derive a peak
        from fitness_by_regime values. The previous code tried to read
        regime dict values as floats — but post Step 10, those values are
        nested dicts like {"fitness": 60, "trades": 100, ...}. The
        isinstance(v, (int, float)) check filtered out everything and
        decay detection was silently disabled.

        Two decay signals trigger demotion to Tier 3:
        1. low_fitness_after_many_runs: total_runs > 20 AND fitness < 15
           (pattern has had its chance and is just not working)
        2. fitness_decay: peak_fitness - current_fitness >= drop_threshold
           AND total_runs > 10 (pattern used to be good and isn't anymore)

        Args:
            session: Database session
            fitness_drop_threshold: Minimum fitness drop to flag (default: 20 points)

        Returns:
            Dict with decaying pattern IDs and stats
        """
        result = await session.exec(select(Pattern).where(Pattern.is_active.is_(True)))
        patterns = result.all()

        decaying = []
        for pattern in patterns:
            current = float(pattern.fitness_score or 0)
            peak = float(pattern.peak_fitness or 0)
            runs = pattern.total_runs or 0

            if runs > 20 and current < 15:
                # Pattern has been tested extensively but scores poorly now
                pattern.tier = 3
                session.add(pattern)
                decaying.append(
                    {
                        "pattern_id": pattern.pattern_id,
                        "name": pattern.name,
                        "fitness": current,
                        "peak": peak,
                        "runs": runs,
                        "reason": "low_fitness_after_many_runs",
                    }
                )
            elif peak - current >= fitness_drop_threshold and runs > 10:
                pattern.tier = 3
                session.add(pattern)
                decaying.append(
                    {
                        "pattern_id": pattern.pattern_id,
                        "name": pattern.name,
                        "fitness": current,
                        "peak": peak,
                        "drop": peak - current,
                        "runs": runs,
                        "reason": "fitness_decay",
                    }
                )

        if decaying:
            await session.commit()
            print(f"[PatternDecay] Flagged {len(decaying)} decaying patterns")

        return {
            "decaying_count": len(decaying),
            "patterns": decaying[:10],  # Sample for caller logging
        }
