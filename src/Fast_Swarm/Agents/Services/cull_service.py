"""
Agent Cull Service - Remove underperforming agents.

This service handles culling the bottom X% of agents based on fitness.

SPECIALIST PROTECTION:
Culling uses average of top-2-or-3 regime fitness scores so that
agents suitable for a roster position (good in 2+ regimes) are
protected while one-trick ponies face realistic culling pressure.
"""

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import desc, select

from ..Models.agent_models import Agent


def get_best_regime_fitness(agent: Agent) -> float:
    """
    Get average of top-2-or-3 regime fitness scores for an agent.

    Uses fitness_by_regime if available, otherwise falls back to fitness_score.
    Average of top regimes ensures agents must be competent across multiple
    conditions for the roster, not just one-trick ponies.

    Args:
        agent: The agent to evaluate

    Returns:
        Average of top-2-or-3 regime fitness scores (or aggregate if no regime data)
    """
    regime_fitness = agent.fitness_by_regime or {}

    if regime_fitness:
        valid_scores = []
        for v in regime_fitness.values():
            if v is None:
                continue
            if isinstance(v, dict):
                fitness = v.get("fitness")
                if isinstance(fitness, (int, float)):
                    valid_scores.append(fitness)
            elif isinstance(v, (int, float)):
                valid_scores.append(v)
        if valid_scores:
            valid_scores.sort(reverse=True)
            top_n = min(3, len(valid_scores))
            return sum(valid_scores[:top_n]) / top_n

    # Fall back to aggregate fitness_score
    return float(agent.fitness_score or 0)


def get_cull_score(agent: Agent) -> float:
    """
    Combined cull score: in-sample fitness weighted by OOS performance.

    DR 2026-04-30 AUDIT FIX: Previous formula penalized agents WITH OOS data.
    An agent with oos_fitness=15 got multiplier ~0.6, while an agent with NO
    OOS data got multiplier 1.0. This inverted protection -- validation was
    punished, ignorance was rewarded.

    New formula:
    - No OOS data: multiplier = 0.9 (slight penalty for uncertainty)
    - OOS ratio >= 0.5 (good generalizer): multiplier = 1.2 (bonus)
    - OOS ratio 0.25-0.5 (moderate): multiplier = 1.0 (neutral)
    - OOS ratio < 0.25 (overfit): multiplier = 0.5 (heavy penalty)
    """
    base = get_best_regime_fitness(agent)
    traits = agent.traits or {}
    oos = traits.get("oos_fitness_score")

    if oos is None or float(oos) < 0:
        return base * 0.9

    is_fitness = float(agent.fitness_score or 0)
    if is_fitness <= 0:
        return 0.0

    ratio = float(oos) / is_fitness
    if ratio >= 0.5:
        return base * 1.2
    elif ratio >= 0.25:
        return base * 1.0
    else:
        return base * 0.5


class AgentCullService:
    """Service for culling underperforming agents."""

    # Minimum backtests required before an agent can be culled
    MIN_BACKTESTS_FOR_CULL = 3  # Must have at least 3 backtests to be evaluated
    MIN_POPULATION = 150  # Never cull below this population

    async def cull_agents(
        self,
        session: AsyncSession,
        cull_percentile: float = 0.3,
        min_population: int | None = None,
        min_backtests: int | None = None,
    ) -> dict:
        """
        Cull the bottom X% of agents by fitness.

        PROTECTION: Agents with fewer than min_backtests are protected from culling.
        This ensures agents are properly evaluated before being removed.

        Args:
            session: Database session
            cull_percentile: Bottom X% to cull (0.3 = bottom 30%)
            min_population: Minimum population to maintain
            min_backtests: Minimum backtests required (default: MIN_BACKTESTS_FOR_CULL)

        Returns:
            Dict with culled agent IDs and stats
        """
        if min_backtests is None:
            min_backtests = self.MIN_BACKTESTS_FOR_CULL
        if min_population is None:
            min_population = self.MIN_POPULATION

        # Get all active agents sorted by fitness
        result = await session.execute(
            select(Agent).where(Agent.status == "active").order_by(desc(Agent.fitness_score))
        )
        agents = result.scalars().all()

        # Split into evaluated (can be culled) and protected (not enough backtests)
        evaluated_agents = []
        protected_agents = []
        for agent in agents:
            backtest_count = agent.backtest_count or 0
            if backtest_count >= min_backtests:
                evaluated_agents.append(agent)
            else:
                protected_agents.append(agent)

        if protected_agents:
            print(f"[Cull] Protected {len(protected_agents)} agents with <{min_backtests} backtests from culling")

        total_agents = len(agents)
        total_evaluated = len(evaluated_agents)

        if total_agents <= min_population:
            return {
                "culled_count": 0,
                "culled_ids": [],
                "remaining_count": total_agents,
                "protected_count": len(protected_agents),
                "message": f"Population ({total_agents}) at or below minimum ({min_population}), skipping cull",
            }

        if total_evaluated == 0:
            return {
                "culled_count": 0,
                "culled_ids": [],
                "remaining_count": total_agents,
                "protected_count": len(protected_agents),
                "message": f"No agents with {min_backtests}+ backtests to evaluate for culling",
            }

        # Calculate how many to cull (from EVALUATED agents only)
        cull_count = int(total_evaluated * cull_percentile)
        # Ensure we don't go below min_population (counting protected agents)
        max_cull = total_agents - min_population
        cull_count = min(cull_count, max_cull)

        if cull_count <= 0:
            return {
                "culled_count": 0,
                "culled_ids": [],
                "remaining_count": total_agents,
                "protected_count": len(protected_agents),
                "message": "No agents to cull",
            }

        # Get the bottom performers FROM EVALUATED AGENTS ONLY
        # Sort by CULL SCORE: regime fitness x OOS multiplier
        # Protects specialists AND penalizes overfit agents
        evaluated_agents.sort(key=lambda a: get_cull_score(a))
        # Pareto-front agents (rank 0) are never removed in a routine cull cycle.
        # pareto_rank is stamped by get_all_agents_ranked; default 999 if missing.
        eligible_to_cull = [a for a in evaluated_agents if getattr(a, "pareto_rank", 999) != 0]
        agents_to_cull = eligible_to_cull[:cull_count]

        # Log OOS-aware culling
        if agents_to_cull:
            sample = agents_to_cull[0]
            oos = (sample.traits or {}).get("oos_fitness_score", "N/A")
            print(
                f"[Cull] OOS-aware culling. Sample: {sample.name} "
                f"aggregate={float(sample.fitness_score or 0):.1f}, "
                f"best_regime={get_best_regime_fitness(sample):.1f}, "
                f"oos={oos}, cull_score={get_cull_score(sample):.1f}"
            )
        culled_ids = []

        for agent in agents_to_cull:
            agent.status = "culled"  # Event listener auto-syncs is_active=False
            session.add(agent)
            culled_ids.append(agent.agent_id)

        await session.commit()

        return {
            "culled_count": len(culled_ids),
            "culled_ids": culled_ids,
            "remaining_count": total_agents - len(culled_ids),
            "cull_threshold_fitness": agents_to_cull[0].fitness_score if agents_to_cull else None,
        }

    async def cull_specific_agents(
        self,
        session: AsyncSession,
        agent_ids: list[str],
    ) -> dict:
        """
        Cull specific agents by ID.

        Args:
            session: Database session
            agent_ids: List of agent IDs to cull

        Returns:
            Dict with culled agent IDs
        """
        result = await session.execute(select(Agent).where(Agent.agent_id.in_(agent_ids)))
        agents = result.scalars().all()

        culled_ids = []
        for agent in agents:
            agent.status = "culled"  # Event listener auto-syncs is_active=False
            session.add(agent)
            culled_ids.append(agent.agent_id)

        await session.commit()

        return {
            "culled_count": len(culled_ids),
            "culled_ids": culled_ids,
        }
