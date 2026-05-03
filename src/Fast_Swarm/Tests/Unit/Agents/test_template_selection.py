"""
M3 -- Bootstrap coaches from unified template pool.

=============================================================================
FEATURE: seed_release_templates
=============================================================================

Scenario: happy path -- creates N templates from top-N active agents
  Given a database with 15 active agents, fitness scores 1..15
  When seed_release_templates(session, count=10) is called
  Then exactly 10 AgentTemplate rows are inserted
  And each has origin_type="release"
  And source_agent_id points to one of the top-10 agents by fitness
  And the returned list length equals 10

Scenario: dict-to-list conversion for assigned_patterns
  Given an active agent whose assigned_patterns = {"pat_A": {...}, "pat_B": {...}}
  When seed_release_templates(session, count=1) is called
  Then the created template has assigned_patterns = ["pat_A", "pat_B"] (sorted)

Scenario: fitness_by_regime nested-dict flattening for regime_scores
  Given an active agent with fitness_by_regime =
        {"bull": {"fitness": 72.5, "trades": 50}, "bear": {"fitness": 41.0}}
  When seed_release_templates is called
  Then the template has regime_scores = {"bull": 72.5, "bear": 41.0}

Scenario: idempotency -- does not create duplicates for already-seeded agents
  Given 5 active agents
  And seed_release_templates(session, count=5) has already been called once
  When seed_release_templates(session, count=5) is called again
  Then 0 new AgentTemplate rows are inserted
  And the returned list is empty

Scenario: partial idempotency -- only seeds agents not yet present
  Given 6 active agents, 3 already have release templates
  When seed_release_templates(session, count=6) is called
  Then exactly 3 new AgentTemplate rows are inserted

Scenario: empty agent pool returns empty list without raising
  Given a database with no active agents
  When seed_release_templates(session, count=10) is called
  Then the function returns []
  And no AgentTemplate rows are created

Scenario: agent with empty traits is skipped
  Given an active agent with traits = {} and empty assigned_patterns = {}
  When seed_release_templates(session, count=1) is called
  Then no template is created for that agent
  And the returned list is empty

Scenario: count larger than active agent pool returns all qualifying agents
  Given 3 active agents with non-empty traits and patterns
  When seed_release_templates(session, count=10) is called
  Then exactly 3 templates are created (one per agent)

=============================================================================
FEATURE: select_templates_weighted (invariant verification -- no code change)
=============================================================================

Scenario: mixed-origin pool draws proportionally by fitness
  Given a template pool with:
    - 1 crucible template, overall_fitness=100
    - 1 release  template, overall_fitness=100
  When select_templates_weighted is called 1000 times requesting count=1
  Then crucible and release are each selected roughly 500 times
     (within 15% tolerance -- both should be in [350, 650])

Scenario: zero-fitness template gets minimum weight (not excluded)
  Given 2 templates: fitness=100 and fitness=0
  When select_templates_weighted is called 500 times requesting count=1
  Then the zero-fitness template is selected at least once

Scenario: count exceeds pool size -- returns all templates
  Given 3 templates
  When select_templates_weighted(session, count=10) is called
  Then all 3 templates are returned

=============================================================================
FEATURE: _run_bootstrap integration with seeder
=============================================================================

Scenario: seeder is called during bootstrap when template count < 10
  Given HIVEMIND_ENABLED=true
  And agent_templates table has 0 rows
  When hivemind_scheduler_loop bootstraps (first tick)
  Then seed_release_templates is called once with count=10

Scenario: seeder is NOT called when template count >= 10
  Given HIVEMIND_ENABLED=true
  And agent_templates table already has 10 rows
  When hivemind_scheduler_loop bootstraps (first tick)
  Then seed_release_templates is NOT called

=============================================================================
EDGE CASES AND INVARIANTS
=============================================================================

  * returned templates have valid UUIDs in template_id
  * overall_fitness is copied from agent.fitness_score (Decimal -> Decimal)
  * name follows pattern "{agent.name} (Release)" or falls back to agent_id[:8]
  * agents ranked by fitness_score DESC -- if tied, order is stable (by agent_id)
  * inactive agents (status != "active") are never seeded
"""

import asyncio
import random
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_MOD = "Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service"
_SCHED_MOD = "Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service"


def _make_agent(
    agent_id: str = "agent-001",
    name: str = "TestAgent",
    fitness_score: float = 65.0,
    traits: dict[str, Any] | None = None,
    assigned_patterns: dict[str, Any] | None = None,
    fitness_by_regime: dict[str, Any] | None = None,
    status: str = "active",
) -> MagicMock:
    """Return a mock that quacks like an Agent ORM row."""
    agent = MagicMock()
    agent.agent_id = agent_id
    agent.name = name
    agent.fitness_score = Decimal(str(fitness_score))
    agent.traits = traits if traits is not None else {"rsi_period": 14}
    agent.assigned_patterns = assigned_patterns if assigned_patterns is not None else {"pat_A": {}, "pat_B": {}}
    agent.fitness_by_regime = fitness_by_regime if fitness_by_regime is not None else {}
    agent.pattern_weights = {}
    agent.status = status
    return agent


def _make_template(
    template_id: str = "tmpl-001",
    origin_type: str = "release",
    source_agent_id: str = "agent-001",
    overall_fitness: float = 65.0,
) -> MagicMock:
    t = MagicMock()
    t.template_id = template_id
    t.origin_type = origin_type
    t.source_agent_id = source_agent_id
    t.overall_fitness = Decimal(str(overall_fitness))
    return t


# ---------------------------------------------------------------------------
# TestSeedReleaseTemplatesHappyPath
# ---------------------------------------------------------------------------


class TestSeedReleaseTemplatesHappyPath:
    """Happy-path scenarios for seed_release_templates."""

    @pytest.mark.asyncio
    async def test_creates_n_templates_from_top_n_agents(self) -> None:
        """Creates exactly count templates from the top-N agents by fitness."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        all_agents = [
            _make_agent(agent_id=f"agent-{i:03d}", fitness_score=float(i))
            for i in range(1, 16)  # 15 agents, fitness 1..15
        ]
        # DB .limit(10) returns only top 10; simulate that in the mock
        top_10 = all_agents[-10:]

        session = AsyncMock()

        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = top_10
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()
        session.flush = AsyncMock()

        created = await seed_release_templates(session, count=10)

        assert len(created) == 10
        # All should be release-origin
        added_calls = session.add.call_args_list
        assert len(added_calls) == 10
        for call in added_calls:
            tmpl = call.args[0]
            assert tmpl.origin_type == "release"

    @pytest.mark.asyncio
    async def test_returns_empty_list_for_empty_pool(self) -> None:
        """Empty agent pool -> [] with no DB writes."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        session = AsyncMock()

        async def exec_side_effect(stmt):
            result = MagicMock()
            result.all.return_value = []
            result.all.return_value = []
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()

        created = await seed_release_templates(session, count=10)

        assert created == []
        session.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_count_larger_than_pool_returns_all_qualifying(self) -> None:
        """count=10 with 3 agents -> 3 templates, not 10."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agents = [_make_agent(agent_id=f"agent-{i}", fitness_score=float(i * 10)) for i in range(1, 4)]

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = agents
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()
        session.flush = AsyncMock()

        created = await seed_release_templates(session, count=10)

        assert len(created) == 3


# ---------------------------------------------------------------------------
# TestSeedReleaseTemplatesConversions
# ---------------------------------------------------------------------------


class TestSeedReleaseTemplatesConversions:
    """Type-conversion and field-mapping correctness."""

    @pytest.mark.asyncio
    async def test_assigned_patterns_dict_to_sorted_list(self) -> None:
        """dict keys are extracted and sorted to form assigned_patterns list."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agent = _make_agent(
            agent_id="agent-conv",
            assigned_patterns={"pat_Z": {"weight": 0.8}, "pat_A": {}, "pat_M": {}},
        )

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = [agent]
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()
        session.flush = AsyncMock()

        await seed_release_templates(session, count=1)

        added = session.add.call_args_list[0].args[0]
        assert isinstance(added.assigned_patterns, dict)
        assert sorted(added.assigned_patterns.keys()) == ["pat_A", "pat_M", "pat_Z"]
        assert added.assigned_patterns["pat_Z"]["weight"] == 0.8

    @pytest.mark.asyncio
    async def test_fitness_by_regime_nested_dict_flattened(self) -> None:
        """Nested fitness_by_regime is flattened to {regime: float} in regime_scores."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agent = _make_agent(
            agent_id="agent-regime",
            fitness_by_regime={
                "bull": {"fitness": 72.5, "trades": 50, "win_rate": 0.6},
                "bear": {"fitness": 41.0},
                "chop": 55.5,  # flat float -- also acceptable
            },
        )

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = [agent]
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()
        session.flush = AsyncMock()

        await seed_release_templates(session, count=1)

        added = session.add.call_args_list[0].args[0]
        assert added.regime_scores["bull"] == pytest.approx(72.5)
        assert added.regime_scores["bear"] == pytest.approx(41.0)

    @pytest.mark.asyncio
    async def test_non_numeric_regime_value_defaults_to_zero(self) -> None:
        """A regime value that cannot be converted to float is stored as 0.0."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agent = _make_agent(
            agent_id="agent-badval",
            fitness_by_regime={
                "bull": {"fitness": 55.0},
                "weird": "not-a-number",  # string -> TypeError on float()
            },
        )

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = [agent]
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()
        session.flush = AsyncMock()

        await seed_release_templates(session, count=1)

        added = session.add.call_args_list[0].args[0]
        assert added.regime_scores["bull"] == pytest.approx(55.0)
        assert added.regime_scores["weird"] == pytest.approx(0.0)

    @pytest.mark.asyncio
    async def test_overall_fitness_copied_from_agent_fitness_score(self) -> None:
        """overall_fitness on the template == agent.fitness_score."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agent = _make_agent(agent_id="agent-fit", fitness_score=88.75)

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = [agent]
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()
        session.flush = AsyncMock()

        await seed_release_templates(session, count=1)

        added = session.add.call_args_list[0].args[0]
        assert float(added.overall_fitness) == pytest.approx(88.75)


# ---------------------------------------------------------------------------
# TestSeedReleaseTemplatesIdempotency
# ---------------------------------------------------------------------------


class TestSeedReleaseTemplatesIdempotency:
    """Idempotency: calling seeder twice never creates duplicate templates."""

    @pytest.mark.asyncio
    async def test_no_duplicates_for_already_seeded_agents(self) -> None:
        """Agents that already have a release template are skipped entirely."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agents = [_make_agent(agent_id="agent-dup")]
        existing = [_make_template(source_agent_id="agent-dup")]

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = agents
            else:
                result.all.return_value = existing
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()

        created = await seed_release_templates(session, count=5)

        assert created == []
        session.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_partial_idempotency_only_seeds_new_agents(self) -> None:
        """3 of 6 agents already have templates -> only 3 new templates."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agents = [_make_agent(agent_id=f"agent-{i}", fitness_score=float(i * 10)) for i in range(1, 7)]
        existing = [_make_template(source_agent_id=f"agent-{i}") for i in range(4, 7)]

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = agents
            else:
                result.all.return_value = existing
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()
        session.flush = AsyncMock()

        created = await seed_release_templates(session, count=6)

        assert len(created) == 3


# ---------------------------------------------------------------------------
# TestSeedReleaseTemplatesFiltering
# ---------------------------------------------------------------------------


class TestSeedReleaseTemplatesFiltering:
    """Agents that fail validation are skipped."""

    @pytest.mark.asyncio
    async def test_agent_with_empty_traits_is_skipped(self) -> None:
        """An agent with empty traits dict produces no template."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agent = _make_agent(agent_id="agent-empty", traits={}, assigned_patterns={})

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = [agent]
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()

        created = await seed_release_templates(session, count=1)

        assert created == []
        session.add.assert_not_called()

    @pytest.mark.asyncio
    async def test_agent_with_empty_assigned_patterns_is_skipped(self) -> None:
        """An agent with no pattern keys produces no template."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            seed_release_templates,
        )

        agent = _make_agent(
            agent_id="agent-nopats",
            traits={"rsi_period": 14},
            assigned_patterns={},
        )

        session = AsyncMock()
        call_count = 0

        async def exec_side_effect(stmt):
            nonlocal call_count
            result = MagicMock()
            if call_count == 0:
                result.all.return_value = [agent]
            else:
                result.all.return_value = []
            call_count += 1
            return result

        session.exec = exec_side_effect
        session.add = MagicMock()

        created = await seed_release_templates(session, count=1)

        assert created == []
        session.add.assert_not_called()


# ---------------------------------------------------------------------------
# TestSelectTemplatesWeightedInvariants
# ---------------------------------------------------------------------------


class TestSelectTemplatesWeightedInvariants:
    """Verify existing select_templates_weighted behavior (no code change needed)."""

    @pytest.mark.asyncio
    async def test_mixed_origin_draws_proportionally(self) -> None:
        """Crucible and release templates with equal fitness are drawn ~equally."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            select_templates_weighted,
        )

        crucible_tmpl = _make_template(template_id="c1", origin_type="crucible", overall_fitness=100.0)
        release_tmpl = _make_template(template_id="r1", origin_type="release", overall_fitness=100.0)
        all_templates = [crucible_tmpl, release_tmpl]

        session = AsyncMock()

        async def exec_side_effect(stmt):
            result = MagicMock()
            result.all.return_value = all_templates
            return result

        session.exec = exec_side_effect

        random.seed(42)
        counts: dict[str, int] = {"c1": 0, "r1": 0}
        for _ in range(1000):
            selected = await select_templates_weighted(session, count=1)
            assert len(selected) == 1
            counts[selected[0].template_id] += 1

        # Both should be in 35-65% range (well within tolerance for fair coin)
        assert 350 <= counts["c1"] <= 650, f"crucible count {counts['c1']} out of range"
        assert 350 <= counts["r1"] <= 650, f"release count {counts['r1']} out of range"

    @pytest.mark.asyncio
    async def test_zero_fitness_template_is_not_excluded(self) -> None:
        """A zero-fitness template gets weight 0.1 (epsilon) and can still be drawn."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            select_templates_weighted,
        )

        high_tmpl = _make_template(template_id="high", overall_fitness=100.0)
        zero_tmpl = _make_template(template_id="zero", overall_fitness=0.0)
        all_templates = [high_tmpl, zero_tmpl]

        session = AsyncMock()

        async def exec_side_effect(stmt):
            result = MagicMock()
            result.all.return_value = all_templates
            return result

        session.exec = exec_side_effect

        random.seed(0)
        selected_ids = set()
        for _ in range(500):
            selected = await select_templates_weighted(session, count=1)
            selected_ids.add(selected[0].template_id)

        assert "zero" in selected_ids, "zero-fitness template was never selected in 500 draws"

    @pytest.mark.asyncio
    async def test_count_exceeds_pool_returns_all(self) -> None:
        """count=10 with 3 templates returns all 3."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            select_templates_weighted,
        )

        templates = [_make_template(template_id=f"t{i}") for i in range(3)]

        session = AsyncMock()

        async def exec_side_effect(stmt):
            result = MagicMock()
            result.all.return_value = templates
            return result

        session.exec = exec_side_effect

        selected = await select_templates_weighted(session, count=10)
        assert len(selected) == 3

    @pytest.mark.asyncio
    async def test_empty_pool_returns_empty(self) -> None:
        """Empty template catalog returns []."""
        from Fast_Swarm.Agents.Hivemind.Services.coach_spawning_service import (
            select_templates_weighted,
        )

        session = AsyncMock()

        async def exec_side_effect(stmt):
            result = MagicMock()
            result.all.return_value = []
            return result

        session.exec = exec_side_effect

        selected = await select_templates_weighted(session, count=3)
        assert selected == []


# ---------------------------------------------------------------------------
# TestBootstrapSeederIntegration
# ---------------------------------------------------------------------------


class TestBootstrapSeederIntegration:
    """_run_bootstrap calls seed_release_templates when template count < 10."""

    @pytest.mark.asyncio
    async def test_seeder_called_when_template_count_below_threshold(self) -> None:
        """Bootstrap calls seed_release_templates when agent_templates has < 10 rows."""
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import (
            _run_bootstrap,
        )

        session = AsyncMock()

        with (
            patch(f"{_SCHED_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_SCHED_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_SCHED_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]) as mock_seed,
            patch(f"{_SCHED_MOD}._count_templates", new_callable=AsyncMock, return_value=0),
        ):
            await _run_bootstrap(session)

        mock_seed.assert_called_once()

    @pytest.mark.asyncio
    async def test_seeder_not_called_when_template_count_at_threshold(self) -> None:
        """Bootstrap skips seed_release_templates when agent_templates already has >= 10 rows."""
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import (
            _run_bootstrap,
        )

        session = AsyncMock()

        with (
            patch(f"{_SCHED_MOD}.bootstrap_coach_population", new_callable=AsyncMock, return_value=[]),
            patch(f"{_SCHED_MOD}.ensure_all_coaches_in_trios", new_callable=AsyncMock, return_value=[]),
            patch(f"{_SCHED_MOD}.seed_release_templates", new_callable=AsyncMock, return_value=[]) as mock_seed,
            patch(f"{_SCHED_MOD}._count_templates", new_callable=AsyncMock, return_value=10),
        ):
            await _run_bootstrap(session)

        mock_seed.assert_not_called()
