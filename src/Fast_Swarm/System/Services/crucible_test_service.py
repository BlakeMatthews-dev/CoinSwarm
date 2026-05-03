"""
Crucible Test Service - The grueling gauntlet.

$100k from start to finish, no resets.

PHASE 1 -- Labeled regime periods (chronological order)
    Every canonical period in CANONICAL_PERIODS runs across all 8 major assets
    at 1h timeframe.  Balance carries forward through the full sequence.
    Per-regime ROI% is recorded for the 9 sub-leaderboards.

PHASE 2 -- Full history for all majors (sequential)
    BTC -> ETH -> SOL -> ADA -> XRP -> DOGE -> BNB -> LTC
    Each asset runs its complete available history at 1h timeframe.
    Balance from Phase 1 carries directly into Phase 2.

SCORE
    final_balance (current_balance column) -- the single overall leaderboard.
    overall_fitness -- ROI% from starting $100k (can be negative).
    regime_scores  -- dict of ROI% per regime type from Phase 1.

9 LEADERBOARDS
    1  overall (final_balance)
    2  crash
    3  blowoff
    4  recovery
    5  bull
    6  bear
    7  sideways
    8  volatile
    9  random
"""

import logging
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from Fast_Swarm.Backtest.Services.backtest_service import calculate_backtest_metrics
from Fast_Swarm.local_agents.backtest.engine import create_backtest_engine
from Fast_Swarm.local_agents.core.canonical_periods import CANONICAL_PERIODS
from Fast_Swarm.local_agents.core.state import AgentRecord

from ..Models.crucible_models import CrucibleEntry
from .crucible_entry_service import GRADUATION_CHILD_COUNT

logger = logging.getLogger(__name__)

STARTING_BALANCE: float = 100_000.0
MAJORS: list[str] = ["BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "BNB", "LTC"]
TIMEFRAME: str = "1h"

# The 8 regime dimensions tracked on the leaderboard (overall is the 9th).
REGIME_KEYS: list[str] = ["crash", "blowoff", "recovery", "bull", "bear", "sideways", "volatile", "random"]

# Role derivation constants
ROLE_THRESHOLD: float = 1.5  # one axis must score 50% higher than its opposite
_OFFENSIVE_REGIMES = ("bull", "blowoff")         # trending-up conditions
_DEFENSIVE_REGIMES = ("bear", "crash")           # capital-preservation conditions
_SPECIALIST_REGIMES = ("sideways", "volatile", "recovery", "random")


def _regime_best(regime_scores: dict[str, float], keys: tuple[str, ...]) -> float:
    """Return the highest score among the given regime keys (0.0 if all absent/None)."""
    vals = [float(regime_scores[k]) for k in keys if k in regime_scores and regime_scores[k] is not None]
    return max(vals) if vals else 0.0


def derive_dominant_role(
    regime_scores: dict[str, float],
) -> tuple[str, str | None]:
    """Classify an agent's role from Phase 1 Crucible regime scores.

    Returns (dominant_role, specialist_regime | None).
    dominant_role in: offensive | defensive | generalist | regime_specialist

    Regime axis mapping:
      offensive  : bull, blowoff
      defensive  : bear, crash
      specialist : sideways, volatile, recovery, random
    """
    if not regime_scores:
        return "generalist", None

    offensive = _regime_best(regime_scores, _OFFENSIVE_REGIMES)
    defensive = _regime_best(regime_scores, _DEFENSIVE_REGIMES)

    # Unconditional: one axis positive, other non-positive
    if defensive > 0 and offensive <= 0:
        return "defensive", None
    if offensive > 0 and defensive <= 0:
        return "offensive", None

    # Specialist: a non-primary regime dwarfs both primary axes
    primary = max(offensive, defensive)
    for name in _SPECIALIST_REGIMES:
        if name not in regime_scores or regime_scores[name] is None:
            continue
        score = float(regime_scores[name])
        if score > 0 and (primary <= 0 or score > primary * ROLE_THRESHOLD):
            return "regime_specialist", name

    # Both positive: threshold comparison
    if offensive > 0 and offensive > defensive * ROLE_THRESHOLD:
        return "offensive", None
    if defensive > 0 and defensive > offensive * ROLE_THRESHOLD:
        return "defensive", None

    # All non-positive: all-negative edge case only.
    # Both positive but below threshold lands here too — that is generalist.
    if offensive <= 0 and defensive <= 0:
        has_nonzero = any(
            regime_scores.get(k) not in (0, 0.0, None)
            for k in _OFFENSIVE_REGIMES + _DEFENSIVE_REGIMES
        )
        if has_nonzero:
            return "defensive", None

    return "generalist", None


def _aggregate_regime_scores(regime_trades: dict[str, list]) -> dict[str, float]:
    """Compute per-regime ROI% from a {regime_key: [trade]} mapping."""
    scores: dict[str, float] = {}
    for rk in REGIME_KEYS:
        trades = regime_trades.get(rk, [])
        if trades:
            metrics = calculate_backtest_metrics(trades)
            scores[rk] = round(metrics.get("total_roi_pct", 0.0) or 0.0, 4)
        else:
            scores[rk] = 0.0
    return scores


async def _spawn_children_for_agent(
    session: AsyncSession,
    agent_id: str,
    count: int = 2,
) -> int:
    """
    Spawn `count` child agents from a graduating agent WITHOUT retiring the parent.

    Used by the Crucible success path: the agent transitions to paper trading
    and simultaneously seeds the next evolutionary generation via children.
    The parent remains active and is NOT modified.

    Returns the number of children actually created (0 if agent not found).
    """
    import uuid as _uuid
    from datetime import UTC as _UTC
    from datetime import datetime as _datetime

    from sqlmodel import select as _select

    from ...Agents.Models.agent_models import Agent
    from ..Services.crucible_entry_service import apply_trait_mutation

    result = await session.exec(_select(Agent).where(Agent.agent_id == agent_id))
    agent = result.first()
    if not agent:
        return 0

    now = _datetime.now(_UTC)
    created = 0
    for i in range(count):
        mutated = apply_trait_mutation(agent.traits or {})
        child = Agent(
            agent_id=str(_uuid.uuid4()),
            name=f"{agent.name or 'Agent'}-G{(agent.generation or 1) + 1}-{i + 1}",
            level=1,
            generation=(agent.generation or 1) + 1,
            status="active",
            traits=mutated,
            assigned_patterns=(agent.assigned_patterns.copy() if isinstance(agent.assigned_patterns, dict) else {}),
            pattern_weights=agent.pattern_weights.copy() if agent.pattern_weights else {},
            parent_a_id=agent.agent_id,
            created_at=now,
            updated_at=now,
        )
        session.add(child)
        created += 1

    await session.commit()
    return created


class CrucibleTestService:
    """Run the Crucible gauntlet for a frozen agent snapshot."""

    def _calculate_crucible_metrics(self, trades: list) -> dict:
        """Compute overall_fitness and per-regime scores from a flat trade list."""
        zero_regimes = dict.fromkeys(REGIME_KEYS, 0.0)
        if not trades:
            return {"overall_fitness": 0.0, "total_pnl_pct": 0.0, "regime_scores": zero_regimes}

        regime_trades: dict[str, list] = {}
        for t in trades:
            regime = getattr(t, "regime", "random") or "random"
            regime_trades.setdefault(regime, []).append(t)

        regime_scores = _aggregate_regime_scores(regime_trades)
        # Fill missing keys with 0.0
        for k in REGIME_KEYS:
            regime_scores.setdefault(k, 0.0)

        total_pnl_pct = sum(getattr(t, "pnl_pct", 0.0) or 0.0 for t in trades)
        n = len(trades)
        overall_fitness = total_pnl_pct / n if n > 0 else 0.0
        return {"overall_fitness": overall_fitness, "total_pnl_pct": total_pnl_pct, "regime_scores": regime_scores}

    async def run_crucible_test(
        self,
        session: AsyncSession,
        entry_id: int,
    ) -> dict:
        result = await session.exec(select(CrucibleEntry).where(CrucibleEntry.id == entry_id))
        entry = result.first()

        if not entry:
            raise ValueError(f"Crucible entry {entry_id} not found")

        if entry.status != "pending":
            return {"status": entry.status, "message": "Test already started or completed"}

        entry.status = "running"
        entry.started_at = datetime.now(UTC)
        session.add(entry)
        await session.commit()

        try:
            # --- Extract pattern snapshots -----------------------------------
            raw = entry.assigned_patterns or []
            if isinstance(raw, dict):
                base_patterns: list[dict] = raw.get("base", [])
            else:
                base_patterns = [p for p in raw if isinstance(p, dict)]

            valid_patterns = [p for p in base_patterns if p.get("entry_conditions") and p.get("pattern_id")]

            if not valid_patterns:
                raise ValueError(
                    f"No testable patterns in snapshot "
                    f"({len(base_patterns)} raw, 0 with entry_conditions). "
                    "Re-enter agent into Crucible to capture a fresh snapshot."
                )

            # --- Build AgentRecord with pattern_copies -----------------------
            agent_record = AgentRecord(
                agent_id=entry.agent_id,
                agent_name=entry.agent_id,
                traits=entry.traits or {},
                pattern_ids=[p["pattern_id"] for p in valid_patterns],
                pattern_copies=valid_patterns,
                pattern_weights=entry.pattern_weights or {},
                generation=0,
            )

            # --- Single engine instance shared across both phases ------------
            engine = create_backtest_engine(patterns={})

            # =================================================================
            # PHASE 1: Canonical regime periods (chronological)
            # =================================================================
            phase1_regime_trades: dict[str, list] = {r: [] for r in REGIME_KEYS}
            phase1_all_trades: list = []

            sorted_periods = sorted(
                CANONICAL_PERIODS.items(),
                key=lambda kv: kv[1]["start"],
            )

            logger.info("[Crucible %d] Phase 1 starting (%d periods)", entry_id, len(sorted_periods))

            for period_name, period_data in sorted_periods:
                regime = period_data["regime"]
                start_dt = datetime.strptime(period_data["start"], "%Y-%m-%d").replace(tzinfo=UTC)
                end_dt = datetime.strptime(period_data["end"], "%Y-%m-%d").replace(tzinfo=UTC)
                start_ts = int(start_dt.timestamp() * 1000)
                end_ts = int(end_dt.timestamp() * 1000)

                for asset in MAJORS:
                    try:
                        trades = engine.run(
                            agent=agent_record,
                            dataset={
                                "assets": [asset],
                                "timeframe": TIMEFRAME,
                                "start_ts": start_ts,
                                "end_ts": end_ts,
                            },
                        )
                        if trades:
                            if regime in phase1_regime_trades:
                                phase1_regime_trades[regime].extend(trades)
                            phase1_all_trades.extend(trades)
                    except Exception as exc:
                        logger.warning(
                            "[Crucible %d] Phase 1 %s/%s skipped: %s",
                            entry_id,
                            period_name,
                            asset,
                            exc,
                        )

            # Per-regime ROI% from Phase 1 canonical period trades
            regime_scores = _aggregate_regime_scores(phase1_regime_trades)

            # Apply Phase 1 PnL to balance (compound from starting_balance)
            if phase1_all_trades:
                p1m = calculate_backtest_metrics(phase1_all_trades)
                phase1_roi = p1m.get("total_roi_pct", 0.0) or 0.0
            else:
                phase1_roi = 0.0

            balance: float = STARTING_BALANCE * (1.0 + phase1_roi / 100.0)

            logger.info(
                "[Crucible %d] Phase 1 done: %d trades roi=%.2f%% balance=$%.0f",
                entry_id,
                len(phase1_all_trades),
                phase1_roi,
                balance,
            )

            # =================================================================
            # PHASE 2: Full history for all majors (sequential)
            # Evict Phase 1's windowed candle cache so Phase 2 fetches full
            # history from the DB for each asset.
            # =================================================================
            engine.preloaded_candles.clear()
            phase2_all_trades: list = []

            logger.info(
                "[Crucible %d] Phase 2 starting (full history, %d majors)",
                entry_id,
                len(MAJORS),
            )

            for asset in MAJORS:
                try:
                    trades = engine.run(
                        agent=agent_record,
                        dataset={"assets": [asset], "timeframe": TIMEFRAME},
                    )
                    if trades:
                        am = calculate_backtest_metrics(trades)
                        asset_roi = am.get("total_roi_pct", 0.0) or 0.0
                        phase2_all_trades.extend(trades)
                        logger.info(
                            "[Crucible %d] Phase 2 %s: %d trades roi=%.2f%%",
                            entry_id,
                            asset,
                            len(trades),
                            asset_roi,
                        )
                    else:
                        logger.info("[Crucible %d] Phase 2 %s: 0 trades", entry_id, asset)
                except Exception as exc:
                    logger.warning("[Crucible %d] Phase 2 %s skipped: %s", entry_id, asset, exc)

            # Compound Phase 2 PnL on Phase 1 balance
            if phase2_all_trades:
                p2m = calculate_backtest_metrics(phase2_all_trades)
                phase2_roi = p2m.get("total_roi_pct", 0.0) or 0.0
                balance = balance * (1.0 + phase2_roi / 100.0)
            else:
                phase2_roi = 0.0

            # =================================================================
            # Final scoring
            # =================================================================
            final_balance = balance
            overall_roi_pct = (final_balance - STARTING_BALANCE) / STARTING_BALANCE * 100.0

            entry.current_balance = final_balance
            entry.overall_fitness = overall_roi_pct
            entry.regime_scores = regime_scores
            entry.status = "completed"
            entry.completed_at = datetime.now(UTC)
            session.add(entry)
            await session.commit()

            logger.info(
                "[Crucible %d] COMPLETE -- agent=%s final_balance=$%.0f roi=%.2f%%",
                entry_id,
                entry.agent_id[:8],
                final_balance,
                overall_roi_pct,
            )

            # Update template status based on crucible result.
            # The agent stays in backtesting. The template gets graduated or failed.
            graduated = False
            if overall_roi_pct >= 0.0:
                graduated = await self._graduate_template(session, entry)
                # Spawn children for continued evolution regardless
                await _spawn_children_for_agent(session, entry.agent_id, GRADUATION_CHILD_COUNT)
                await session.commit()
            else:
                await self._fail_template(session, entry)
                await _spawn_children_for_agent(session, entry.agent_id, GRADUATION_CHILD_COUNT)
                await session.commit()

            return {
                "entry_id": entry_id,
                "status": "completed",
                "final_balance": round(final_balance, 2),
                "overall_roi_pct": round(overall_roi_pct, 4),
                "regime_scores": regime_scores,
                "phase1_trades": len(phase1_all_trades),
                "phase2_trades": len(phase2_all_trades),
                "graduated_to_paper": graduated,
            }

        except Exception as exc:
            logger.error("[Crucible %d] Test failed: %s", entry_id, exc, exc_info=True)
            entry.status = "failed"
            session.add(entry)
            await session.commit()
            return {"status": "failed", "error": str(exc)}

    async def _graduate_template(self, session: AsyncSession, entry: CrucibleEntry) -> bool:
        """
        Mark the template as 'graduated' so coaches can select it.
        The original agent stays in backtesting and keeps evolving.
        """
        try:
            from Fast_Swarm.Agents.Hivemind.Models.coach_models import AgentTemplate

            result = await session.exec(select(AgentTemplate).where(AgentTemplate.source_crucible_entry_id == entry.id))
            template = result.first()
            if template:
                template.status = "graduated"
                dominant_role, specialist_regime = derive_dominant_role(entry.regime_scores or {})
                template.dominant_role = dominant_role
                template.specialist_regime = specialist_regime
                session.add(template)
                logger.info(
                    "[Crucible] TEMPLATE GRADUATED: %s (from agent %s, roi=%.2f%% role=%s)",
                    template.template_id[:8],
                    entry.agent_id[:8],
                    float(entry.overall_fitness),
                    dominant_role,
                )
                return True
            else:
                logger.warning("[Crucible] No template found for entry %d", entry.id)
                return False
        except Exception as exc:
            logger.warning("[Crucible] Graduate template failed: %s", exc)
            return False

    async def _fail_template(self, session: AsyncSession, entry: CrucibleEntry) -> bool:
        """Mark the template as 'failed' so coaches skip it."""
        try:
            from Fast_Swarm.Agents.Hivemind.Models.coach_models import AgentTemplate

            result = await session.exec(select(AgentTemplate).where(AgentTemplate.source_crucible_entry_id == entry.id))
            template = result.first()
            if template:
                template.status = "failed"
                session.add(template)
                logger.info(
                    "[Crucible] TEMPLATE FAILED: %s (from agent %s, roi=%.2f%%)",
                    template.template_id[:8],
                    entry.agent_id[:8],
                    float(entry.overall_fitness),
                )
                return True
            return False
        except Exception as exc:
            logger.warning("[Crucible] Fail template error: %s", exc)
            return False
