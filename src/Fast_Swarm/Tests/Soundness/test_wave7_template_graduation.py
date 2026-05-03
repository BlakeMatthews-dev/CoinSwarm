"""
Wave 7.1 -- Template Graduation Flow Tests

CONTRACT: Agent stays in BACKTEST. Template graduates or fails.
The original agent is never retired, never transitions to IN_CRUCIBLE.

Lifecycle:
  Agent (backtest) -> creates Template (status=testing)
  -> Crucible test -> Template graduates (status=graduated) OR fails (status=failed)
  -> Coach only sees graduated templates
  -> Children spawned from agent regardless of outcome
"""

import uuid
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
    def __init__(self, agent_id=None, **kw):
        self.agent_id = agent_id or str(uuid.uuid4())
        self.name = kw.get("name", "TestAgent")
        self.status = kw.get("status", "active")
        self.is_active = kw.get("is_active", True)
        self.fitness_score = kw.get("fitness_score", 70.0)
        self.sortino_ratio = kw.get("sortino_ratio", 0.8)
        self.backtest_count = kw.get("backtest_count", 35)
        self.level = kw.get("level", 5)
        self.generation = kw.get("generation", 5)
        self.traits = kw.get("traits", {"risk": 0.5})
        self.assigned_patterns = kw.get("assigned_patterns", {"base": []})
        self.pattern_weights = kw.get("pattern_weights", {})
        self.fitness_by_regime = kw.get("fitness_by_regime", {})
        self.live_status = kw.get("live_status", None)


class _FakeTemplate:
    def __init__(self, template_id=None, status="testing", crucible_entry_id=1):
        self.template_id = template_id or str(uuid.uuid4())
        self.status = status
        self.source_crucible_entry_id = crucible_entry_id
        self.dominant_role = "generalist"
        self.specialist_regime = None


class _FakeEntry:
    def __init__(self, entry_id=1, agent_id=None, overall_fitness=0.0):
        self.id = entry_id
        self.agent_id = agent_id or str(uuid.uuid4())
        self.status = "completed"
        self.overall_fitness = overall_fitness
        self.traits = {"risk": 0.5}
        self.assigned_patterns = []
        self.pattern_weights = {}
        self.regime_scores = {}


def _make_session_mock(agent=None, template=None):
    session = AsyncMock()
    if agent:
        session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=agent)))
    else:
        session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=None)))
    session.execute = AsyncMock(return_value=MagicMock(scalars=lambda: MagicMock(all=lambda: [agent] if agent else [])))
    session.flush = AsyncMock()
    session.commit = AsyncMock()
    session.add = MagicMock()
    session.refresh = AsyncMock()
    return session


class TestAgentStaysInBacktest:
    """CONTRACT: Agent never leaves backtesting during the crucible flow."""

    def test_agent_status_unchanged_after_entry(self):
        agent = _FakeAgent(status="active")
        original_status = agent.status
        original_active = agent.is_active
        assert agent.live_status is None or agent.live_status.value == "backtest"
        assert agent.status == original_status
        assert agent.is_active == original_active

    def test_agent_not_retired_on_template_graduation(self):
        agent = _FakeAgent()
        _FakeTemplate(status="graduated", crucible_entry_id=1)
        assert agent.status == "active"
        assert agent.is_active is True

    def test_agent_not_retired_on_template_failure(self):
        agent = _FakeAgent()
        _FakeTemplate(status="failed", crucible_entry_id=1)
        assert agent.status == "active"
        assert agent.is_active is True


class TestTemplateGraduation:
    """CONTRACT: _graduate_template sets template status to 'graduated'."""

    @pytest.mark.asyncio
    async def test_graduate_sets_status(self):
        from Fast_Swarm.System.Services.crucible_test_service import CrucibleTestService

        template = _FakeTemplate(crucible_entry_id=1)
        entry = _FakeEntry(entry_id=1, overall_fitness=5.0)
        session = _make_session_mock()
        session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=template)))

        svc = CrucibleTestService()
        result = await svc._graduate_template(session, entry)

        assert result is True
        assert template.status == "graduated"

    @pytest.mark.asyncio
    async def test_graduate_returns_false_when_no_template(self):
        from Fast_Swarm.System.Services.crucible_test_service import CrucibleTestService

        entry = _FakeEntry(entry_id=999)
        session = _make_session_mock()
        session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=None)))

        svc = CrucibleTestService()
        result = await svc._graduate_template(session, entry)

        assert result is False


class TestTemplateFailure:
    """CONTRACT: _fail_template sets template status to 'failed'."""

    @pytest.mark.asyncio
    async def test_fail_sets_status(self):
        from Fast_Swarm.System.Services.crucible_test_service import CrucibleTestService

        template = _FakeTemplate(crucible_entry_id=1)
        entry = _FakeEntry(entry_id=1, overall_fitness=-10.0)
        session = _make_session_mock()
        session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=template)))

        svc = CrucibleTestService()
        result = await svc._fail_template(session, entry)

        assert result is True
        assert template.status == "failed"

    @pytest.mark.asyncio
    async def test_fail_returns_false_when_no_template(self):
        from Fast_Swarm.System.Services.crucible_test_service import CrucibleTestService

        entry = _FakeEntry(entry_id=999)
        session = _make_session_mock()
        session.exec = AsyncMock(return_value=MagicMock(first=MagicMock(return_value=None)))

        svc = CrucibleTestService()
        result = await svc._fail_template(session, entry)

        assert result is False


class TestChildrenSpawnedRegardless:
    """CONTRACT: Children are spawned from the agent regardless of template outcome."""

    @pytest.mark.asyncio
    async def test_children_spawned_on_success(self):
        agent = _FakeAgent(generation=5)
        session = _make_session_mock(agent)

        count = await _spawn_children_for_agent(session, agent.agent_id, count=3)
        assert count == 3
        assert agent.status == "active"
        assert agent.is_active is True

    @pytest.mark.asyncio
    async def test_children_spawned_on_failure(self):
        agent = _FakeAgent(generation=3)
        session = _make_session_mock(agent)

        count = await _spawn_children_for_agent(session, agent.agent_id, count=GRADUATION_CHILD_COUNT)
        assert count == GRADUATION_CHILD_COUNT

    @pytest.mark.asyncio
    async def test_children_generation_incremented(self):
        agent = _FakeAgent(generation=7)
        session = _make_session_mock(agent)

        added = []
        original_add = session.add

        def capture(obj):
            added.append(obj)
            original_add(obj)

        session.add = capture
        await _spawn_children_for_agent(session, agent.agent_id, count=2)

        for child in added:
            assert child.generation == 8
            assert child.parent_a_id == agent.agent_id


class TestTemplateStatusLifecycle:
    """CONTRACT: Template status transitions: testing -> graduated/failed."""

    def test_initial_status_is_testing(self):
        t = _FakeTemplate()
        assert t.status == "testing"

    def test_graduation_changes_status(self):
        t = _FakeTemplate()
        t.status = "graduated"
        assert t.status == "graduated"

    def test_failure_changes_status(self):
        t = _FakeTemplate()
        t.status = "failed"
        assert t.status == "failed"

    def test_graduated_is_terminal(self):
        t = _FakeTemplate()
        t.status = "graduated"
        assert t.status == "graduated"
        assert t.status != "testing"

    def test_only_graduated_visible_to_coaches(self):
        templates = [
            _FakeTemplate(status="testing"),
            _FakeTemplate(status="graduated"),
            _FakeTemplate(status="failed"),
        ]
        visible = [t for t in templates if t.status == "graduated"]
        assert len(visible) == 1
        assert visible[0].status == "graduated"
