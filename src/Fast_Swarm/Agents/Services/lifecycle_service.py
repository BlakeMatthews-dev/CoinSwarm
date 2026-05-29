"""
AgentLifecycleService - Unified agent lifecycle management.

Single entry point for all agent creation, mutation, and removal operations.
Delegates to AgentSpawnService for canonical trait handling, validation,
memory inheritance, and descriptive naming.

Replaces the ad-hoc calls to:
  - AgentSpawnService (directly)
  - AgentEvolutionService (inline trait mutation)
  - evolution_service.trigger_evolution()
"""

from sqlalchemy.ext.asyncio import AsyncSession

from Fast_Swarm.Agents.Services.cull_service import AgentCullService
from Fast_Swarm.Agents.Services.ranking_service import AgentRankingService
from Fast_Swarm.Agents.Services.spawn_service import AgentSpawnService


class AgentLifecycleService:
    """
    Unified agent lifecycle: spawn, clone, crossover, cull.

    All trait generation and mutation goes through AgentSpawnService
    (which uses trait_service for proper crossover/mutation).
    This service adds the inbreeding guard from the old evolution_service
    and provides a single class for the orchestrator and API routes to use.
    """

    def __init__(self) -> None:
        self.spawn = AgentSpawnService()
        self.cull = AgentCullService()
        self.ranking = AgentRankingService()

    async def spawn_fresh(
        self,
        session: AsyncSession,
        count: int,
        generation: int = 1,
    ) -> list:
        return await self.spawn.spawn_new_agents(
            session=session,
            count=count,
            generation=generation,
        )

    async def clone(
        self,
        session: AsyncSession,
        parent_id: str,
        mutation_rate: float = 0.1,
    ):
        return await self.spawn.spawn_clone(
            session=session,
            parent_id=parent_id,
            mutation_rate=mutation_rate,
        )

    async def crossover(
        self,
        session: AsyncSession,
        parent_a_id: str,
        parent_b_id: str,
        mutation_rate: float = 0.05,
    ):
        return await self.spawn.spawn_child(
            session=session,
            parent_a_id=parent_a_id,
            parent_b_id=parent_b_id,
            mutation_rate=mutation_rate,
        )

    async def batch_clone(
        self,
        session: AsyncSession,
        parent_ids: list[str],
        mutation_rate: float = 0.1,
    ) -> tuple[list, list]:
        cloned = []
        failures = []
        for pid in parent_ids:
            try:
                child = await self.spawn.spawn_clone(
                    session=session,
                    parent_id=pid,
                    mutation_rate=mutation_rate,
                )
                if child:
                    cloned.append(child)
                else:
                    failures.append({"parent_id": pid, "error": "spawn_clone returned None"})
            except Exception as e:
                failures.append({"parent_id": pid, "error": str(e)})
        return cloned, failures

    @staticmethod
    def are_same_lineage(agent_a, agent_b) -> bool:
        """Inbreeding guard: check if two agents share direct parentage."""
        a_parents = {agent_a.parent_a_id, agent_a.parent_b_id} - {None}
        b_parents = {agent_b.parent_a_id, agent_b.parent_b_id} - {None}

        if agent_a.agent_id in b_parents or agent_b.agent_id in a_parents:
            return True
        return bool(a_parents & b_parents)
