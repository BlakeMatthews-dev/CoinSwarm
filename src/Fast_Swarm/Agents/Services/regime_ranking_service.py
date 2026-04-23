"""
Regime Ranking Service.

Ranks agents by their fitness performance in each market regime.
Used by promotion validator to check top quintile eligibility.

Spec:
- Extract fitness scores from agent.fitness_by_regime dict
- Rank agents within each regime by fitness
- Return dict mapping regime_name -> ranked_agent_list
"""

from typing import Any, Dict, List

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ...Agents.Models.agent_models import Agent


class RegimeRankingService:
    """Service for ranking agents by regime-specific fitness."""

    async def rank_agents_by_regime(
        self,
        session: AsyncSession,
    ) -> Dict[str, List[Agent]]:
        """
        Rank all agents by their fitness performance in each regime.

        Returns:
            Dict mapping regime_name (e.g., "bull", "neutral", "bear")
            to a list of agents ranked by fitness in that regime
            (best performance first)
        """
        # Get all agents with fitness_by_regime data
        result = await session.execute(select(Agent))
        all_agents = result.scalars().all()

        # Filter agents that have regime fitness data
        agents_with_regime_data = [
            agent for agent in all_agents if agent.fitness_by_regime and isinstance(agent.fitness_by_regime, dict)
        ]

        if not agents_with_regime_data:
            return {}

        # Extract all unique regime names
        all_regimes = set()
        for agent in agents_with_regime_data:
            all_regimes.update(agent.fitness_by_regime.keys())

        # Rank agents within each regime
        regime_rankings = {}

        for regime in all_regimes:
            # Filter agents that have data for this regime
            agents_in_regime = [agent for agent in agents_with_regime_data if regime in agent.fitness_by_regime]

            if not agents_in_regime:
                continue

            # Get regime fitness data for each agent
            regime_fitness_data = []

            for agent in agents_in_regime:
                regime_data = agent.fitness_by_regime[regime]

                # Fitness can be a dict or a number
                if isinstance(regime_data, dict):
                    fitness = regime_data.get("fitness", 0)
                else:
                    fitness = float(regime_data) if regime_data is not None else 0

                # Skip agents with no/invalid fitness
                if fitness is None or fitness == 0:
                    continue

                regime_fitness_data.append((agent, fitness))

            # Sort by fitness (highest first)
            regime_fitness_data.sort(key=lambda x: x[1], reverse=True)

            # Extract sorted agents
            ranked_agents = [agent_data[0] for agent_data in regime_fitness_data]

            regime_rankings[regime] = ranked_agents

        return regime_rankings

    async def get_regime_rankings_for_agent(
        self,
        session: AsyncSession,
        agent_id: str,
    ) -> Dict[str, int]:
        """
        Get an agent's rank position in each regime.

        Returns:
            Dict mapping regime_name -> agent's rank (0-indexed)
            Returns -1 if agent has no data for that regime
        """
        # Get agent rankings by regime
        regime_rankings = await self.rank_agents_by_regime(session)

        # Find agent's position in each regime
        agent_regime_ranks = {}

        for regime, ranked_agents in regime_rankings.items():
            try:
                # Find agent by ID
                agent_index = next(i for i, agent in enumerate(ranked_agents) if agent.agent_id == agent_id)
                agent_regime_ranks[regime] = agent_index
            except StopIteration:
                # Agent not in this regime's ranking
                agent_regime_ranks[regime] = -1

        return agent_regime_ranks


# Singleton instance
_regime_ranking: RegimeRankingService | None = None


def get_regime_ranking() -> RegimeRankingService:
    """Get singleton regime ranking service."""
    global _regime_ranking
    if _regime_ranking is None:
        _regime_ranking = RegimeRankingService()
    return _regime_ranking
