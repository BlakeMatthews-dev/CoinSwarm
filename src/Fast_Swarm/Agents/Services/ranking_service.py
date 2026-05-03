"""
Agent Ranking Service - Calculate fitness and rank agents.

This service handles fitness calculation and ranking of agents.
"""

from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import func, select

from ..Models.agent_models import Agent


def _dominates(a: dict, b: dict) -> bool:
    """True if a weakly beats b on both objectives and strictly beats on at least one.

    Uses sortino_ratio (path efficiency) and calmar_ratio (catastrophic-loss resilience).
    None values are treated as 0.0 so that unscored agents lose to scored ones.
    """
    sa = a.get("sortino_ratio") or 0.0
    ca = a.get("calmar_ratio") or 0.0
    sb = b.get("sortino_ratio") or 0.0
    cb = b.get("calmar_ratio") or 0.0
    return (sa >= sb and ca >= cb) and (sa > sb or ca > cb)


def pareto_rank(agents: list[dict]) -> list[dict]:
    """Fast non-dominated sort (NSGA-II, Deb et al. 2002).

    Assigns 'pareto_rank' key to each dict in-place.
    Rank 0 = Pareto front (non-dominated).
    Rank k = dominated only by agents of rank < k.
    O(N^2) for M=2 objectives — sufficient for N <= 5000.
    """
    n = len(agents)
    if n == 0:
        return agents

    dominated_by_count = [0] * n
    i_dominates: list[list[int]] = [[] for _ in range(n)]
    front_0: list[int] = []

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if _dominates(agents[i], agents[j]):
                i_dominates[i].append(j)
            elif _dominates(agents[j], agents[i]):
                dominated_by_count[i] += 1
        if dominated_by_count[i] == 0:
            agents[i]["pareto_rank"] = 0
            front_0.append(i)

    current_front = front_0
    rank = 0
    while current_front:
        next_front: list[int] = []
        for i in current_front:
            for j in i_dominates[i]:
                dominated_by_count[j] -= 1
                if dominated_by_count[j] == 0:
                    agents[j]["pareto_rank"] = rank + 1
                    next_front.append(j)
        rank += 1
        current_front = next_front

    return agents


def _effective_fitness(agent: Agent) -> float:
    """Compute effective fitness penalizing overfitting via OOS ratio.

    OOS fitness of -1.0 means the agent failed OOS validation entirely
    and is excluded from breeding/ranking (returns 0.0).
    """
    base = float(agent.fitness_score or 0)
    traits = agent.traits or {}
    oos = traits.get("oos_fitness_score")

    if oos is None:
        return base

    # Hard exclusion: OOS failure marker
    if isinstance(oos, (int, float)) and float(oos) < 0:
        return 0.0

    if base > 0:
        oos_ratio = min(float(oos) / base, 1.0)
    else:
        oos_ratio = 1.0

    if oos_ratio >= 0.5:
        multiplier = 1.0
    elif oos_ratio >= 0.25:
        multiplier = 0.5 + oos_ratio
    else:
        multiplier = 0.3

    return base * multiplier


class AgentRankingService:
    """Service for ranking agents by fitness."""

    async def rank_agents(
        self,
        session: AsyncSession,
        agent_ids: list[str] | None = None,
    ) -> list[dict]:
        """
        Rank agents by effective fitness (OOS-penalized).

        Args:
            session: Database session
            agent_ids: Optional list of specific agent IDs to rank (default: all active)

        Returns:
            List of agents with rankings
        """
        query = select(Agent).where(Agent.status == "active")

        if agent_ids:
            query = query.where(Agent.agent_id.in_(agent_ids))

        result = await session.exec(query)
        agents = list(result.all())
        agents.sort(key=_effective_fitness, reverse=True)

        ranked = []
        for rank, agent in enumerate(agents, start=1):
            ranked.append(
                {
                    "rank": rank,
                    "agent_id": agent.agent_id,
                    "fitness_score": agent.fitness_score,
                    "effective_fitness": round(_effective_fitness(agent), 4),
                    "sharpe_ratio": agent.sharpe_ratio,
                    "win_rate": agent.win_rate,
                    "total_trades": agent.total_trades,
                    "generation": agent.generation,
                }
            )

        return ranked

    async def get_all_agents_ranked(
        self,
        session: AsyncSession,
    ) -> list[Agent]:
        """
        Get all active agents ranked by effective fitness (OOS-penalized, descending).

        Used by evolution cycle to select breeders, clones, and survivors.

        Args:
            session: Database session

        Returns:
            List of all active agents, sorted by effective fitness (best first)
        """
        query = select(Agent).where(Agent.status == "active")
        result = await session.execute(query)
        agents = list(result.scalars().all())
        agents.sort(key=_effective_fitness, reverse=True)

        # Stamp pareto_rank in-memory (not persisted to DB).
        # Converts to dicts for the pure pareto_rank function, then maps back.
        agent_dicts = [
            {"agent_id": a.agent_id, "sortino_ratio": a.sortino_ratio, "calmar_ratio": a.calmar_ratio}
            for a in agents
        ]
        pareto_rank(agent_dicts)
        rank_map = {d["agent_id"]: d["pareto_rank"] for d in agent_dicts}
        for a in agents:
            a.__dict__["pareto_rank"] = rank_map.get(a.agent_id, 999)

        return agents

    async def get_top_agents(
        self,
        session: AsyncSession,
        top_n: int = 10,
        top_percentile: float | None = None,
    ) -> list[Agent]:
        """
        Get top performing agents by effective fitness (OOS-penalized).

        Args:
            session: Database session
            top_n: Number of top agents to return (if top_percentile not set)
            top_percentile: Top X% to return (overrides top_n)

        Returns:
            List of top agents
        """
        if top_percentile:
            count_result = await session.exec(select(func.count(Agent.id)).where(Agent.status == "active"))
            total = count_result.one()
            limit = max(1, int(total * top_percentile))
        else:
            limit = top_n

        result = await session.execute(select(Agent).where(Agent.status == "active"))
        agents = list(result.scalars().all())
        agents.sort(key=_effective_fitness, reverse=True)
        return agents[:limit]

    async def get_bottom_agents(
        self,
        session: AsyncSession,
        bottom_n: int = 10,
        bottom_percentile: float | None = None,
    ) -> list[Agent]:
        """
        Get bottom performing agents by effective fitness (OOS-penalized).

        Args:
            session: AsyncSession
            bottom_n: Number of bottom agents to return (if bottom_percentile not set)
            bottom_percentile: Bottom X% to return (overrides bottom_n)

        Returns:
            List of bottom agents
        """
        if bottom_percentile:
            count_result = await session.exec(select(func.count(Agent.id)).where(Agent.status == "active"))
            total = count_result.one()
            limit = max(1, int(total * bottom_percentile))
        else:
            limit = bottom_n

        result = await session.execute(select(Agent).where(Agent.status == "active"))
        agents = list(result.scalars().all())
        agents.sort(key=_effective_fitness)
        return agents[:limit]

    async def calculate_population_stats(
        self,
        session: AsyncSession,
    ) -> dict:
        """
        Calculate population-wide statistics using SQL aggregation.

        Returns:
            Dict with population stats
        """
        # Single SQL query for all aggregates
        result = await session.exec(
            select(
                func.count(Agent.id).label("total"),
                func.avg(Agent.fitness_score).label("avg_fitness"),
                func.max(Agent.fitness_score).label("max_fitness"),
                func.min(Agent.fitness_score).label("min_fitness"),
                func.avg(Agent.generation).label("avg_generation"),
                func.max(Agent.generation).label("max_generation"),
            ).where(Agent.status == "active")
        )
        row = result.one()

        if not row.total:
            return {
                "total_agents": 0,
                "avg_fitness": 0,
                "max_fitness": 0,
                "min_fitness": 0,
                "avg_generation": 0,
            }

        # Median requires a separate query (percentile_cont in PostgreSQL)
        from sqlmodel import text

        median_result = await session.execute(
            text("""
                SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY fitness_score)
                FROM agents WHERE status = 'active' AND fitness_score IS NOT NULL
            """)
        )
        median_fitness = median_result.scalar() or 0

        return {
            "total_agents": row.total,
            "avg_fitness": round(float(row.avg_fitness or 0), 4),
            "max_fitness": float(row.max_fitness or 0),
            "min_fitness": float(row.min_fitness or 0),
            "median_fitness": round(float(median_fitness), 4),
            "avg_generation": round(float(row.avg_generation or 0), 2),
            "max_generation": int(row.max_generation or 0),
        }
