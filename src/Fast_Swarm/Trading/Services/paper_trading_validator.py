"""
Promotion gate for paper trading.

Checks that an agent has passed the Crucible AND satisfies the full
population-level promotion validation (PROMO-2) before being allowed to
start paper trading.
"""

import logging

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

logger = logging.getLogger(__name__)

GRADUATION_THRESHOLD: float = 40.0


async def check_promotion_gate(
    session: AsyncSession,
    agent_id: str,
    agent,
    bypass_crucible_check: bool = False,
) -> dict | None:
    """
    Run all pre-promotion checks.

    Returns None on success (gate passes), or an error dict on failure.
    Callers should return the error dict immediately when it is non-None.
    """
    if bypass_crucible_check:
        return None

    from Fast_Swarm.System.Models.crucible_models import CrucibleEntry

    crucible_result = await session.exec(
        select(CrucibleEntry)
        .where(CrucibleEntry.agent_id == agent_id)
        .where(CrucibleEntry.status == "completed")
        .order_by(CrucibleEntry.completed_at.desc())
    )
    crucible_entry = crucible_result.first()

    if not crucible_entry:
        return {"error": "Agent has not passed Crucible", "agent_id": agent_id}

    if not crucible_entry.overall_fitness or crucible_entry.overall_fitness < GRADUATION_THRESHOLD:
        return {
            "error": (
                f"Agent Crucible fitness ({crucible_entry.overall_fitness}) "
                f"below threshold ({GRADUATION_THRESHOLD})"
            ),
            "agent_id": agent_id,
        }

    # PROMO-2: full re-validation against current population rankings.
    from Fast_Swarm.Agents.Models.agent_models import Agent
    from Fast_Swarm.Agents.Services.regime_ranking_service import get_regime_ranking
    from Fast_Swarm.Validation.promotion_validator import validate_promotion_eligibility

    overall_result = await session.execute(
        select(Agent).where(Agent.is_active).order_by(Agent.fitness_score.desc())
    )
    overall_ranking = overall_result.scalars().all()
    regime_rankings = await get_regime_ranking().rank_agents_by_regime(session)

    is_valid, reason = validate_promotion_eligibility(
        agent=agent.model_dump(),
        ranking=[a.model_dump() for a in overall_ranking],
        regime_rankings={r: [a.model_dump() for a in rs] for r, rs in regime_rankings.items()},
    )
    if not is_valid:
        return {"error": f"Promotion validation failed: {reason}", "agent_id": agent_id}

    return None
