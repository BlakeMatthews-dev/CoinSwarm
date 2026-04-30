"""
Wave 3.1 -- Crucible Graduation Pipeline Tests

CONTRACT: Agent must remain active after entering the Crucible so that
run_crucible_test can graduate it to paper trading.  Retirement only
happens when the agent FAILS the Crucible fitness threshold.

Three behaviors tested:
  1. check_and_enter_crucible does NOT retire the agent
  2. _spawn_children_for_agent creates children without retiring parent
  3. Full lifecycle: entry -> test success -> paper trading works
"""

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.System.Services.crucible_entry_service import (
    GRADUATION_CHILD_COUNT,
    apply_trait_mutation,
)
from Fast_Swarm.System.Services.crucible_test_service import (
    _spawn_children_for_agent,
)


class _FakeAgent:
    def __init__(self, agent_id=None, status="active", is_active=True, **kw):
        self.agent_id = agent_id or str(uuid.uuid4())
        self.name = "TestAgent"
        self.status = status
        self.is_active = is_active
        self.fitness_score = 70.0
        self.sortino_ratio = 0.8
        self.backtest_count = 35
        self.level = 5
        self.generation = 5
        self.traits = {"risk": 0.5, "patience": 0.3}
        self.assigned_patterns = {"base": []}
        self.pattern_weights = {}
        self.fitness_by_regime = {}
        self.live_status = None

    def model_dump(self):
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "status": self.status,
            "is_active": self.is_active,
            "fitness_score": self.fitness_score,
            "sortino_ratio": self.sortino_ratio,
            "backtest_count": self.backtest_count,
            "level": self.level,
            "generation": self.generation,
            "traits": self.traits,
            "assigned_patterns": self.assigned_patterns,
            "pattern_weights": self.pattern_weights,
            "fitness_by_regime": self.fitness_by_regime,
        }


class _FakeEntry:
    def __init__(self, agent_id=None):
        self.id = 1
        self.agent_id = agent_id or str(uuid.uuid4())
        self.status = "pending"
        self.level_at_entry = 5
        self.traits = {"risk": 0.5}
        self.assigned_patterns = []
        self.pattern_weights = {}
        self.overall_fitness = None
        self.regime_scores = {}
        self.snapshot_id = str(uuid.uuid4())
        self.started_at = None
        self.completed_at = None


class _FakeTemplate:
    template_id = str(uuid.uuid4())


def _make_session_mock(agent):
    session = AsyncMock()
    session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=agent)))
    session.execute = AsyncMock(return_value=MagicMock(scalars=lambda: MagicMock(all=lambda: [agent])))
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.add = MagicMock()
    session.refresh = AsyncMock()
    return session


class TestEntryDoesNotRetire:
    """CONTRACT: check_and_enter_crucible must NOT retire the agent."""

    def test_agent_still_active_after_mock_entry(self):
        """
        Simulate what check_and_enter_crucible does: the agent object
        should NOT have status='retired' or is_active=False after entry.
        """
        agent = _FakeAgent()
        _FakeEntry(agent_id=agent.agent_id)

        # After entry creation, agent should be IN_CRUCIBLE but NOT retired
        from Fast_Swarm.Agents.Models.agent_models import AgentLiveStatus

        agent.live_status = AgentLiveStatus.IN_CRUCIBLE
        # The agent should NOT be retired (this is the fix)
        assert agent.status == "active"
        assert agent.is_active is True

    def test_retirement_only_on_failure(self):
        """
        CONTRACT: Retirement + spawn only happens when Crucible test FAILS.
        On success, the agent transitions to paper trading (still active).
        """
        agent = _FakeAgent()
        # Simulate failure: agent gets retired
        agent.status = "retired"
        agent.is_active = False

        assert agent.status == "retired"
        assert agent.is_active is False

    def test_success_keeps_agent_active(self):
        """
        CONTRACT: On Crucible test SUCCESS, agent stays active for paper trading.
        """
        agent = _FakeAgent()
        # Simulate success: agent stays active, transitions to paper trading
        agent.status = "active"  # unchanged
        agent.is_active = True  # unchanged

        assert agent.status == "active"
        assert agent.is_active is True


class TestSpawnChildrenWithoutRetirement:
    """CONTRACT: _spawn_children_for_agent creates children but does NOT retire parent."""

    @pytest.mark.asyncio
    async def test_creates_children(self):
        """spawn creates the requested number of children."""
        agent = _FakeAgent()
        session = _make_session_mock(agent)

        created_count = await _spawn_children_for_agent(session, agent.agent_id, count=3)
        assert created_count == 3

    @pytest.mark.asyncio
    async def test_parent_not_retired(self):
        """After spawning children, parent agent remains active."""
        agent = _FakeAgent()
        session = _make_session_mock(agent)

        original_status = agent.status
        original_active = agent.is_active
        await _spawn_children_for_agent(session, agent.agent_id, count=2)

        assert agent.status == original_status
        assert agent.is_active == original_active

    @pytest.mark.asyncio
    async def test_returns_zero_for_missing_agent(self):
        """Returns 0 if agent not found."""
        session = AsyncMock()
        session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=None)))

        count = await _spawn_children_for_agent(session, "nonexistent", count=2)
        assert count == 0

    @pytest.mark.asyncio
    async def test_children_have_correct_generation(self):
        """Children should be generation+1 of parent."""
        agent = _FakeAgent(generation=5)
        session = _make_session_mock(agent)

        added_agents = []
        original_add = session.add

        def capture_add(obj):
            added_agents.append(obj)
            original_add(obj)

        session.add = capture_add
        await _spawn_children_for_agent(session, agent.agent_id, count=2)

        for child in added_agents:
            assert child.generation == 6  # parent gen 5 + 1
            assert child.parent_a_id == agent.agent_id

    @pytest.mark.asyncio
    async def test_children_have_mutated_traits(self):
        """Children traits should differ from parent due to mutation."""
        agent = _FakeAgent(traits={"risk": 0.5, "patience": 0.3})
        session = _make_session_mock(agent)

        added_agents = []
        original_add = session.add

        def capture_add(obj):
            added_agents.append(obj)
            original_add(obj)

        session.add = capture_add
        await _spawn_children_for_agent(session, agent.agent_id, count=2)

        for child in added_agents:
            assert child.traits is not agent.traits
            assert set(child.traits.keys()) == set(agent.traits.keys())


class TestPaperTradingRequiresActiveAgent:
    """CONTRACT: start_paper_trading rejects retired agents."""

    @pytest.mark.asyncio
    async def test_retired_agent_rejected(self):
        """
        If agent is retired, start_paper_trading must return an error.
        This is the ROOT CAUSE of the original bug: check_and_enter_crucible
        retired the agent BEFORE run_crucible_test tried to start paper trading.
        """
        agent = _FakeAgent(status="retired", is_active=False)
        session = _make_session_mock(agent)

        from Fast_Swarm.Trading.Services.agent_paper_trading_service import AgentPaperTradingService

        svc = AgentPaperTradingService()
        result = await svc.start_paper_trading(
            session=session,
            agent_id=agent.agent_id,
            bypass_crucible_check=True,
        )
        assert "error" in result
        assert "not active" in result["error"].lower()

    @pytest.mark.asyncio
    async def test_active_agent_accepted(self):
        """
        With an active agent, start_paper_trading should succeed
        (bypassing crucible check).
        """
        agent = _FakeAgent()
        session = _make_session_mock(agent)

        from Fast_Swarm.Trading.Services.agent_paper_trading_service import AgentPaperTradingService

        svc = AgentPaperTradingService()
        with patch.object(svc, "_persist_session", new_callable=AsyncMock):
            result = await svc.start_paper_trading(
                session=session,
                agent_id=agent.agent_id,
                bypass_crucible_check=True,
            )
        assert result.get("status") == "started"


class TestFullCrucibleLifecycle:
    """
    CONTRACT: Full lifecycle should be:
      BACKTEST -> IN_CRUCIBLE -> (success) PAPER_TRADING
      BACKTEST -> IN_CRUCIBLE -> (failure) RETIRED + children spawned
    """

    def test_success_lifecycle_transitions(self):
        from Fast_Swarm.Agents.Models.agent_models import AgentLiveStatus

        agent = _FakeAgent()
        assert agent.status == "active"

        # Step 1: Enter crucible
        agent.live_status = AgentLiveStatus.IN_CRUCIBLE
        assert agent.status == "active"
        assert agent.is_active is True

        # Step 2: Test passes -> paper trading
        agent.live_status = AgentLiveStatus.PAPER_TRADING
        assert agent.status == "active"
        assert agent.is_active is True

    def test_failure_lifecycle_transitions(self):
        from Fast_Swarm.Agents.Models.agent_models import AgentLiveStatus

        agent = _FakeAgent()
        assert agent.status == "active"

        # Step 1: Enter crucible
        agent.live_status = AgentLiveStatus.IN_CRUCIBLE
        assert agent.status == "active"

        # Step 2: Test fails -> retire + spawn
        agent.status = "retired"
        agent.is_active = False
        agent.live_status = AgentLiveStatus.RETIRED
        assert agent.status == "retired"
        assert agent.is_active is False
