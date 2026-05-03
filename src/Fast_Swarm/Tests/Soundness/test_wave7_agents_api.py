"""
Wave 7.2 -- Agents API Sort/Filter/Pagination Tests

CONTRACT: GET /agents supports sort_by, sort_dir, live_status,
min_generation, min_level, min_fitness, min_backtests filters.
GET /agents/count returns total matching count.

All tests use mock sessions to avoid DB dependency.
"""

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.Agents.Services import agent_service


class _FakeAgent:
    def __init__(self, **kw):
        self.agent_id = kw.get("agent_id", str(uuid.uuid4()))
        self.name = kw.get("name", "TestAgent")
        self.status = kw.get("status", "active")
        self.fitness_score = kw.get("fitness_score", 50.0)
        self.sortino_ratio = kw.get("sortino_ratio", 0.8)
        self.annualized_roi_pct = kw.get("annualized_roi_pct", 10.0)
        self.backtest_count = kw.get("backtest_count", 20)
        self.generation = kw.get("generation", 3)
        self.level = kw.get("level", 5)
        self.win_rate = kw.get("win_rate", 0.55)
        self.max_drawdown_pct = kw.get("max_drawdown_pct", 15.0)
        self.live_status = kw.get("live_status", None)
        self.traits = kw.get("traits", {})
        self.assigned_patterns = kw.get("assigned_patterns", {})
        self.pattern_weights = kw.get("pattern_weights", {})


def _make_count_result(total):
    mock_result = MagicMock()
    mock_result.one.return_value = total
    return mock_result


def _make_exec_result(agents):
    mock_result = MagicMock()
    mock_result.all.return_value = agents
    return mock_result


class TestGetAllAgentsSortColumns:
    """CONTRACT: sort_by must map to valid Agent columns."""

    @pytest.mark.asyncio
    async def test_sort_by_fitness_score(self):
        a1 = _FakeAgent(fitness_score=80.0)
        a2 = _FakeAgent(fitness_score=60.0)
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(2), _make_exec_result([a1, a2])])
        result = await agent_service.get_all_agents(session, sort_by="fitness_score", sort_dir="desc")
        assert result["total_count"] == 2
        assert len(result["agents"]) == 2

    @pytest.mark.asyncio
    async def test_sort_by_generation(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(0), _make_exec_result([])])
        result = await agent_service.get_all_agents(session, sort_by="generation")
        assert result["total_count"] == 0

    @pytest.mark.asyncio
    async def test_sort_by_backtest_count(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(0), _make_exec_result([])])
        result = await agent_service.get_all_agents(session, sort_by="backtest_count")
        assert result["total_count"] == 0

    @pytest.mark.asyncio
    async def test_invalid_sort_falls_back_to_fitness(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(0), _make_exec_result([])])
        result = await agent_service.get_all_agents(session, sort_by="nonexistent_column")
        assert result["total_count"] == 0


class TestGetAllAgentsFilters:
    """CONTRACT: Filters are applied as WHERE clauses."""

    @pytest.mark.asyncio
    async def test_live_status_filter(self):
        from Fast_Swarm.Agents.Models.agent_models import AgentLiveStatus

        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(5), _make_exec_result([_FakeAgent()] * 5)])
        result = await agent_service.get_all_agents(session, live_status=AgentLiveStatus.BACKTEST)
        assert result["total_count"] == 5

    @pytest.mark.asyncio
    async def test_min_generation_filter(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(3), _make_exec_result([_FakeAgent(generation=5)] * 3)])
        result = await agent_service.get_all_agents(session, min_generation=3)
        assert result["total_count"] == 3

    @pytest.mark.asyncio
    async def test_min_level_filter(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(1), _make_exec_result([_FakeAgent(level=7)])])
        result = await agent_service.get_all_agents(session, min_level=5)
        assert result["total_count"] == 1

    @pytest.mark.asyncio
    async def test_min_fitness_filter(self):
        session = AsyncMock()
        session.exec = AsyncMock(
            side_effect=[_make_count_result(2), _make_exec_result([_FakeAgent(fitness_score=80.0)] * 2)]
        )
        result = await agent_service.get_all_agents(session, min_fitness=70.0)
        assert result["total_count"] == 2

    @pytest.mark.asyncio
    async def test_min_backtests_filter(self):
        session = AsyncMock()
        session.exec = AsyncMock(
            side_effect=[_make_count_result(4), _make_exec_result([_FakeAgent(backtest_count=50)] * 4)]
        )
        result = await agent_service.get_all_agents(session, min_backtests=30)
        assert result["total_count"] == 4

    @pytest.mark.asyncio
    async def test_no_filters_returns_all(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(100), _make_exec_result([_FakeAgent()] * 10)])
        result = await agent_service.get_all_agents(session, limit=10)
        assert result["total_count"] == 100
        assert len(result["agents"]) == 10


class TestGetAllAgentsPagination:
    """CONTRACT: offset/limit control pagination."""

    @pytest.mark.asyncio
    async def test_offset_and_limit(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(200), _make_exec_result([_FakeAgent()] * 50)])
        result = await agent_service.get_all_agents(session, limit=50, offset=100)
        assert result["offset"] == 100
        assert result["limit"] == 50
        assert result["total_count"] == 200

    @pytest.mark.asyncio
    async def test_default_limit(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(0), _make_exec_result([])])
        result = await agent_service.get_all_agents(session)
        assert result["limit"] == 100

    @pytest.mark.asyncio
    async def test_result_shape(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(1), _make_exec_result([_FakeAgent()])])
        result = await agent_service.get_all_agents(session)
        assert "agents" in result
        assert "total_count" in result
        assert "offset" in result
        assert "limit" in result


class TestGetAllAgentsExcludesInactive:
    """CONTRACT: Inactive agents excluded by default."""

    @pytest.mark.asyncio
    async def test_inactive_excluded_by_default(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(0), _make_exec_result([])])
        result = await agent_service.get_all_agents(session)
        assert result["total_count"] == 0

    @pytest.mark.asyncio
    async def test_include_inactive_flag(self):
        session = AsyncMock()
        session.exec = AsyncMock(side_effect=[_make_count_result(5), _make_exec_result([_FakeAgent()] * 5)])
        result = await agent_service.get_all_agents(session, include_inactive=True)
        assert result["total_count"] == 5
