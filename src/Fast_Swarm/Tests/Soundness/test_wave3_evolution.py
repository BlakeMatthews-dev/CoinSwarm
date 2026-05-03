"""
Wave 3+5 Tests: OOS cull protection, generation validation, Hivemind fixes.
"""

from unittest.mock import MagicMock

import pytest


class TestOOSProtection:
    """CONTRACT: OOS data PROTECTS agents, does not penalize them."""

    def _make_agent(self, fitness=60, oos=None):
        agent = MagicMock()
        agent.fitness_score = fitness
        agent.traits = {}
        if oos is not None:
            agent.traits["oos_fitness_score"] = oos
        agent.fitness_by_regime = {"bull": {"fitness": fitness * 0.8}, "bear": {"fitness": fitness * 1.2}}
        return agent

    def test_oos_generalizer_gets_bonus(self):
        from Fast_Swarm.Agents.Services.cull_service import get_cull_score

        agent = self._make_agent(fitness=60, oos=45)
        score = get_cull_score(agent)
        assert score > 60, f"Generalizer (oos=45, fitness=60) should get bonus, got {score}"

    def test_no_oos_gets_slight_penalty(self):
        from Fast_Swarm.Agents.Services.cull_service import get_cull_score

        agent = self._make_agent(fitness=60, oos=None)
        score = get_cull_score(agent)
        assert score < 60, f"No-OOS agent should get slight penalty, got {score}"

    def test_oos_generalizer_protected_over_no_oos(self):
        from Fast_Swarm.Agents.Services.cull_service import get_cull_score

        agent_with_oos = self._make_agent(fitness=60, oos=45)
        agent_without_oos = self._make_agent(fitness=60, oos=None)

        assert get_cull_score(agent_with_oos) > get_cull_score(agent_without_oos), (
            "Agent with proven OOS generalization must have higher cull score"
        )

    def test_overfit_agent_heavily_penalized(self):
        from Fast_Swarm.Agents.Services.cull_service import get_cull_score

        agent = self._make_agent(fitness=80, oos=10)
        score = get_cull_score(agent)
        assert score < 80 * 0.6, f"Overfit agent should be heavily penalized, got {score}"


class TestGenerationValidation:
    """CONTRACT: Generation validation accepts max(parent_a, parent_b) + 1."""

    def test_clone_generation_correct(self):
        from Fast_Swarm.Validation.spawning_validator import validate_generation_tracking

        ok, err = validate_generation_tracking(3, 2)
        assert ok, err

    def test_crossover_child_takes_max_parent_gen(self):
        from Fast_Swarm.Validation.spawning_validator import validate_generation_tracking

        ok, err = validate_generation_tracking(6, 1, 5)
        assert ok, f"Child gen=6 from parents gen=1 and gen=5 should be valid: {err}"

    def test_crossover_child_wrong_gen_rejected(self):
        from Fast_Swarm.Validation.spawning_validator import validate_generation_tracking

        ok, err = validate_generation_tracking(2, 1, 5)
        assert not ok, "Child gen=2 from parents gen=1 and gen=5 should be rejected"

    def test_single_parent_still_works(self):
        from Fast_Swarm.Validation.spawning_validator import validate_generation_tracking

        ok, err = validate_generation_tracking(5, 4)
        assert ok, err

    def test_generation_too_high_rejected(self):
        from Fast_Swarm.Validation.spawning_validator import validate_generation_tracking

        ok, err = validate_generation_tracking(10, 1, 5)
        assert not ok, "Child gen=10 from parents gen=1 and gen=5 should be rejected"


class TestHivemindDecisionDirection:
    """CONTRACT: TrioDecision.direction is int, not string."""

    def test_decision_uses_int_not_string(self):
        import inspect

        source = inspect.getsource(lambda: None)
        import Fast_Swarm.Agents.Hivemind.Services.hivemind_orchestrator as mod

        source = open(mod.__file__).read()
        assert 'decision.direction == "hold"' not in source, "Must not compare direction to string 'hold'"
        assert 'decision.direction == "long"' not in source, "Must not compare direction to string 'long'"
        assert "decision.direction == 0" in source, "Must compare direction to int 0 for hold"
        assert "decision.direction > 0" in source, "Must compare direction to int >0 for long"


class TestHoldVoteWeight:
    """CONTRACT: HOLD votes have non-zero weight."""

    def test_hold_weight_formula_excludes_abs_direction(self):
        import Fast_Swarm.Agents.Hivemind.Services.trio_voting_service as mod

        source = open(mod.__file__).read()
        assert "abs(hd.direction)" not in source, (
            "Weight formula must NOT include abs(hd.direction) -- it zeroes HOLD votes"
        )
        assert "hd.confidence * hd.coach_elo" in source, (
            "Weight formula should be confidence * elo (direction determines bucket)"
        )
