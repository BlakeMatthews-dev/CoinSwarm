"""
Tests for PARETO-1: Unified Pareto Front (Sortino x Calmar).

Covers:
  - Pure-function tests for _dominates and pareto_rank (13 tests)
  - Cull-service rank-0 protection integration (3 tests)
  - Breeding-order sort integration (2 tests)
  - Cache stat pareto_front_size (2 tests)

No database required. All tests use plain dicts or _FakeAgent objects.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from Fast_Swarm.Agents.Services.cull_service import AgentCullService
from Fast_Swarm.Agents.Services.ranking_service import _dominates, pareto_rank
from Fast_Swarm.System.Services.state_cache_service import StateCacheService

# =============================================================================
# Helpers
# =============================================================================


def _agent_dict(sortino: float = 0.0, calmar: float = 0.0) -> dict:
    return {"sortino_ratio": sortino, "calmar_ratio": calmar}


class _FakeAgent:
    """Plain class so getattr(..., 999) works correctly without MagicMock noise."""

    def __init__(
        self,
        agent_id: str,
        fitness_score: float = 50.0,
        backtest_count: int = 10,
        **kwargs,
    ):
        self.agent_id = agent_id
        self.name = f"Agent-{agent_id}"
        self.fitness_score = fitness_score
        self.backtest_count = backtest_count
        self.status = "active"
        self.is_active = True
        self.fitness_by_regime = None
        self.traits: dict = {}
        for k, v in kwargs.items():
            setattr(self, k, v)


def _mock_session_with_agents(agents):
    session = AsyncMock()
    execute_result = MagicMock()
    scalars_mock = MagicMock()
    scalars_mock.all.return_value = agents
    execute_result.scalars.return_value = scalars_mock
    session.execute = AsyncMock(return_value=execute_result)
    session.commit = AsyncMock()
    session.add = MagicMock()
    return session


# =============================================================================
# Section 1 -- Pure function tests for _dominates and pareto_rank
# =============================================================================


class TestParetoRank:

    def test_single_agent_is_rank_0(self):
        agents = [_agent_dict(1.5, 1.0)]
        pareto_rank(agents)
        assert agents[0]["pareto_rank"] == 0

    def test_clearly_dominated_agent_is_rank_1(self):
        a = _agent_dict(2.0, 2.0)
        b = _agent_dict(1.0, 1.0)  # dominated by a on both axes
        pareto_rank([a, b])
        assert a["pareto_rank"] == 0
        assert b["pareto_rank"] == 1

    def test_two_incomparable_agents_both_rank_0(self):
        a = _agent_dict(sortino=2.0, calmar=0.5)
        b = _agent_dict(sortino=0.5, calmar=2.0)
        pareto_rank([a, b])
        assert a["pareto_rank"] == 0
        assert b["pareto_rank"] == 0

    def test_three_agent_chain_produces_ranks_0_1_2(self):
        a = _agent_dict(3.0, 3.0)
        b = _agent_dict(2.0, 2.0)
        c = _agent_dict(1.0, 1.0)
        pareto_rank([a, b, c])
        assert a["pareto_rank"] == 0
        assert b["pareto_rank"] == 1
        assert c["pareto_rank"] == 2

    def test_empty_list_returns_empty(self):
        assert pareto_rank([]) == []

    def test_equal_agents_neither_dominates_each_other(self):
        a = _agent_dict(1.5, 1.5)
        b = _agent_dict(1.5, 1.5)
        pareto_rank([a, b])
        assert a["pareto_rank"] == 0
        assert b["pareto_rank"] == 0

    def test_none_sortino_treated_as_zero(self):
        a = _agent_dict(sortino=1.0, calmar=0.5)
        b = {"sortino_ratio": None, "calmar_ratio": 0.5}
        pareto_rank([a, b])
        assert a["pareto_rank"] == 0
        assert b["pareto_rank"] == 1

    def test_none_calmar_treated_as_zero(self):
        a = _agent_dict(sortino=0.5, calmar=1.0)
        b = {"sortino_ratio": 0.5, "calmar_ratio": None}
        pareto_rank([a, b])
        assert a["pareto_rank"] == 0
        assert b["pareto_rank"] == 1

    def test_pareto_rank_does_not_remove_anything(self):
        agents = [_agent_dict(i * 0.5, i * 0.3) for i in range(10)]
        before = len(agents)
        pareto_rank(agents)
        assert len(agents) == before

    def test_both_none_dominated_by_any_positive_agent(self):
        weak = {"sortino_ratio": None, "calmar_ratio": None}  # effective 0, 0
        strong = _agent_dict(0.1, 0.1)
        pareto_rank([weak, strong])
        assert strong["pareto_rank"] == 0
        assert weak["pareto_rank"] == 1

    def test_large_population_only_dominant_agent_on_front(self):
        # Agent 0 dominates all others (highest on both axes).
        # This exercises O(N^2) loop across 50 agents.
        agents = [_agent_dict((50 - i) * 0.1, (50 - i) * 0.1) for i in range(50)]
        pareto_rank(agents)
        front = [a for a in agents if a["pareto_rank"] == 0]
        assert len(front) == 1
        assert agents[0]["pareto_rank"] == 0

    def test_rank_stamps_are_integers(self):
        agents = [_agent_dict(2.0, 1.0), _agent_dict(1.0, 0.5)]
        pareto_rank(agents)
        for a in agents:
            assert isinstance(a["pareto_rank"], int)

    def test_dominates_helper_strict_on_at_least_one_axis(self):
        # Equal on both -> neither dominates
        a = {"sortino_ratio": 1.0, "calmar_ratio": 1.0}
        b = {"sortino_ratio": 1.0, "calmar_ratio": 1.0}
        assert not _dominates(a, b)
        assert not _dominates(b, a)

        # Strictly better sortino, equal calmar -> DOES dominate
        c = {"sortino_ratio": 1.5, "calmar_ratio": 1.0}
        assert _dominates(c, a)
        assert not _dominates(a, c)


# =============================================================================
# Section 2 -- Cull-service rank-0 protection
# =============================================================================


class TestParetoProtectionInCull:

    @pytest.mark.asyncio
    async def test_rank_0_agent_never_culled_even_below_scalar_threshold(self):
        # rank0 has worst fitness but must not be culled because pareto_rank==0.
        rank0 = _FakeAgent("rank0", fitness_score=1.0, pareto_rank=0)
        bad1 = _FakeAgent("bad1", fitness_score=2.0, pareto_rank=1)
        bad2 = _FakeAgent("bad2", fitness_score=3.0, pareto_rank=1)
        good = _FakeAgent("good", fitness_score=90.0, pareto_rank=0)

        session = _mock_session_with_agents([good, bad2, bad1, rank0])
        svc = AgentCullService()
        result = await svc.cull_agents(session, cull_percentile=0.5, min_population=0)

        assert "rank0" not in result["culled_ids"], "Rank-0 agent must not be culled"
        assert "good" not in result["culled_ids"]

    @pytest.mark.asyncio
    async def test_rank_1_agents_eligible_for_cull(self):
        keeper = _FakeAgent("keeper", fitness_score=80.0, pareto_rank=0)
        cullme = _FakeAgent("cullme", fitness_score=5.0, pareto_rank=1)

        session = _mock_session_with_agents([keeper, cullme])
        svc = AgentCullService()
        result = await svc.cull_agents(session, cull_percentile=0.5, min_population=0)

        assert "cullme" in result["culled_ids"]
        assert "keeper" not in result["culled_ids"]

    @pytest.mark.asyncio
    async def test_agents_without_pareto_rank_are_eligible(self):
        # An agent without pareto_rank attribute defaults to 999 -> eligible.
        keeper = _FakeAgent("keeper", fitness_score=80.0, pareto_rank=0)
        unranked = _FakeAgent("unranked", fitness_score=5.0)  # no pareto_rank attr

        assert not hasattr(unranked, "pareto_rank")

        session = _mock_session_with_agents([keeper, unranked])
        svc = AgentCullService()
        result = await svc.cull_agents(session, cull_percentile=0.5, min_population=0)

        assert "unranked" in result["culled_ids"]
        assert "keeper" not in result["culled_ids"]


# =============================================================================
# Section 3 -- Breeding sort: (pareto_rank, -fitness)
# =============================================================================


class TestParetoBreedingOrder:

    def test_rank_0_agents_sorted_before_rank_1(self):
        agents = [
            _FakeAgent("rank1_fit", fitness_score=99.0, pareto_rank=1),
            _FakeAgent("rank0_weak", fitness_score=10.0, pareto_rank=0),
        ]
        agents.sort(key=lambda a: (getattr(a, "pareto_rank", 999), -(a.fitness_score or 0)))
        assert agents[0].agent_id == "rank0_weak"
        assert agents[1].agent_id == "rank1_fit"

    def test_within_rank_scalar_fitness_breaks_ties(self):
        agents = [
            _FakeAgent("rank0_low", fitness_score=20.0, pareto_rank=0),
            _FakeAgent("rank0_high", fitness_score=80.0, pareto_rank=0),
            _FakeAgent("rank1_any", fitness_score=99.0, pareto_rank=1),
        ]
        agents.sort(key=lambda a: (getattr(a, "pareto_rank", 999), -(a.fitness_score or 0)))
        ids = [a.agent_id for a in agents]
        assert ids == ["rank0_high", "rank0_low", "rank1_any"]


# =============================================================================
# Section 4 -- Cache stats pareto_front_size
# =============================================================================


class TestCacheStatsFrontSize:

    def test_pareto_front_size_zero_before_any_ranking(self):
        svc = StateCacheService()
        stats = svc.get_cache_stats()
        assert stats["pareto_front_size"] == 0

    def test_pareto_front_size_reflects_agent_index(self):
        svc = StateCacheService()
        svc.agent_index = {
            "a1": {"agent_id": "a1", "pareto_rank": 0},
            "a2": {"agent_id": "a2", "pareto_rank": 0},
            "a3": {"agent_id": "a3", "pareto_rank": 1},
            "a4": {"agent_id": "a4"},  # no pareto_rank key
        }
        stats = svc.get_cache_stats()
        assert stats["pareto_front_size"] == 2
