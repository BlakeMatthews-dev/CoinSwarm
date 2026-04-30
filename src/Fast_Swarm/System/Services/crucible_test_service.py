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

logger = logging.getLogger(__name__)

STARTING_BALANCE: float = 100_000.0
MAJORS: list[str] = ["BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "BNB", "LTC"]
TIMEFRAME: str = "1h"

# The 8 regime dimensions tracked on the leaderboard (overall is the 9th).
REGIME_KEYS: list[str] = [
    "crash", "blowoff", "recovery", "bull", "bear", "sideways", "volatile", "random"
]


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
            assigned_patterns=(
                agent.assigned_patterns.copy()
                if isinstance(agent.assigned_patterns, dict)
                else {}
            ),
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

            valid_patterns = [
                p for p in base_patterns
                if p.get("entry_conditions") and p.get("pattern_id")
            ]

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
                            entry_id, period_name, asset, exc,
                        )

            # Per-regime ROI% from Phase 1 canonical period trades
            regime_scores: dict[str, float] = {}
            for rk in REGIME_KEYS:
                rt = phase1_regime_trades.get(rk, [])
                if rt:
                    rm = calculate_backtest_metrics(rt)
                    regime_scores[rk] = round(rm.get("total_roi_pct", 0.0) or 0.0, 4)
                else:
                    regime_scores[rk] = 0.0

            # Apply Phase 1 PnL to balance (compound from starting_balance)
            if phase1_all_trades:
                p1m = calculate_backtest_metrics(phase1_all_trades)
                phase1_roi = p1m.get("total_roi_pct", 0.0) or 0.0
            else:
                phase1_roi = 0.0

            balance: float = STARTING_BALANCE * (1.0 + phase1_roi / 100.0)

            logger.info(
                "[Crucible %d] Phase 1 done: %d trades roi=%.2f%% balance=$%.0f",
                entry_id, len(phase1_all_trades), phase1_roi, balance,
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
                entry_id, len(MAJORS),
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
                            entry_id, asset, len(trades), asset_roi,
                        )
                    else:
                        logger.info("[Crucible %d] Phase 2 %s: 0 trades", entry_id, asset)
                except Exception as exc:
                    logger.warning(
                        "[Crucible %d] Phase 2 %s skipped: %s", entry_id, asset, exc
                    )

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
                entry_id, entry.agent_id[:8], final_balance, overall_roi_pct,
            )

            # Auto-graduate: any positive ROI after the full gauntlet earns paper trading.
            graduated = False
            if overall_roi_pct >= 0.0:
                graduated = await self._auto_graduate(session, entry)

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

    async def _auto_graduate(self, session: AsyncSession, entry: CrucibleEntry) -> bool:
        """Start paper trading for an agent that survived the full gauntlet with positive ROI."""
        try:
            from ...Trading.Services.agent_paper_trading_service import AgentPaperTradingService

            svc = AgentPaperTradingService()
            result = await svc.start_paper_trading(
                session=session,
                agent_id=entry.agent_id,
                symbols=["BTC/USDT", "ETH/USDT", "SOL/USDT"],
                initial_balance=float(entry.current_balance),
                bypass_crucible_check=True,
            )
            ok = "error" not in result
            if ok:
                logger.info(
                    "[Crucible] GRADUATED: %s -> paper trading roi=%.2f%%",
                    entry.agent_id[:8], float(entry.overall_fitness),
                )
            else:
                logger.warning("[Crucible] Paper start failed: %s", result)
            return ok
        except Exception as exc:
            logger.warning("[Crucible] Auto-graduate failed: %s", exc)
            return False
