"""
Crucible Graduation Gate Tests — CONTRACT-BASED (pure-unit, no DB)

Tests the 4-condition gate (docs/CRUCIBLE.md:91-106) and the trait
mutation helper. No database required.
"""

import random

import pytest

from Fast_Swarm.System.Services.crucible_entry_service import (
    GRADUATION_BACKTEST_FLOOR,
    GRADUATION_FITNESS_FLOOR,
    GRADUATION_SORTINO_FLOOR,
    apply_trait_mutation,
    meets_graduation_gate,
)

# =============================================================================
# Helpers
# =============================================================================


class _FakeAgent:
    """Minimal stand-in for Agent model fields checked by the gate."""

    def __init__(
        self,
        fitness_score=65.0,
        sortino_ratio=0.8,
        backtest_count=35,
    ):
        self.fitness_score = fitness_score
        self.sortino_ratio = sortino_ratio
        self.backtest_count = backtest_count


# =============================================================================
# meets_graduation_gate
# =============================================================================


class TestMeetsGraduationGate:
    """CONTRACT: All 4 conditions must pass or the gate returns False."""

    def test_all_conditions_met_passes(self):
        ok, reason = meets_graduation_gate(_FakeAgent())
        assert ok is True
        assert reason == ""

    def test_at_exact_thresholds_passes(self):
        ok, _ = meets_graduation_gate(
            _FakeAgent(
                fitness_score=GRADUATION_FITNESS_FLOOR,
                sortino_ratio=GRADUATION_SORTINO_FLOOR,
                backtest_count=GRADUATION_BACKTEST_FLOOR,
            )
        )
        assert ok is True

    def test_low_fitness_fails(self):
        ok, reason = meets_graduation_gate(_FakeAgent(fitness_score=GRADUATION_FITNESS_FLOOR - 0.1))
        assert ok is False
        assert "fitness" in reason.lower()

    def test_zero_fitness_fails(self):
        ok, reason = meets_graduation_gate(_FakeAgent(fitness_score=0.0))
        assert ok is False

    def test_low_sortino_fails(self):
        ok, reason = meets_graduation_gate(_FakeAgent(sortino_ratio=GRADUATION_SORTINO_FLOOR - 0.01))
        assert ok is False
        assert "sortino" in reason.lower()

    def test_none_sortino_fails(self):
        """Agents with no Sortino data must not graduate."""
        ok, reason = meets_graduation_gate(_FakeAgent(sortino_ratio=None))
        assert ok is False
        assert "sortino" in reason.lower()

    def test_low_backtest_count_fails(self):
        ok, reason = meets_graduation_gate(_FakeAgent(backtest_count=GRADUATION_BACKTEST_FLOOR - 1))
        assert ok is False
        assert "backtest" in reason.lower()

    def test_zero_backtest_count_fails(self):
        ok, reason = meets_graduation_gate(_FakeAgent(backtest_count=0))
        assert ok is False

    def test_none_backtest_count_fails(self):
        ok, _ = meets_graduation_gate(_FakeAgent(backtest_count=None))
        assert ok is False

    def test_conditions_checked_independently(self):
        """Two conditions failing still returns False with a reason."""
        ok, reason = meets_graduation_gate(_FakeAgent(fitness_score=10.0, sortino_ratio=None, backtest_count=5))
        assert ok is False
        # reason mentions whichever condition fails first
        assert reason != ""


# =============================================================================
# apply_trait_mutation
# =============================================================================


class TestApplyTraitMutation:
    def test_returns_copy_not_inplace(self):
        traits = {"patience": 0.5, "risk": 0.3}
        mutated = apply_trait_mutation(traits)
        assert mutated is not traits

    def test_same_keys(self):
        traits = {"patience": 0.5, "risk": 0.3, "tag": "short_term"}
        mutated = apply_trait_mutation(traits)
        assert set(mutated.keys()) == set(traits.keys())

    def test_non_numeric_unchanged(self):
        traits = {"label": "trend", "patience": 0.5}
        mutated = apply_trait_mutation(traits)
        assert mutated["label"] == "trend"

    def test_zero_values_unchanged(self):
        """Zero trait values are not mutated (noise = 0 * rate = 0)."""
        traits = {"zero_trait": 0, "normal": 0.5}
        mutated = apply_trait_mutation(traits)
        assert mutated["zero_trait"] == 0

    def test_mutated_values_differ_with_seed(self):
        """With a fixed seed, at least one numeric trait changes."""
        random.seed(42)
        traits = {"patience": 0.5, "risk": 0.3, "momentum": 0.7}
        mutated = apply_trait_mutation(traits, rate=0.05)
        changed = sum(1 for k in traits if isinstance(traits[k], float) and mutated[k] != traits[k])
        assert changed > 0

    def test_zero_rate_returns_equal_values(self):
        """Rate=0 → no mutation (all values preserved exactly)."""
        traits = {"patience": 0.5, "risk": 0.3}
        mutated = apply_trait_mutation(traits, rate=0.0)
        for key in traits:
            if isinstance(traits[key], float):
                assert mutated[key] == pytest.approx(traits[key])

    def test_empty_traits(self):
        assert apply_trait_mutation({}) == {}


# =============================================================================
# Constant sanity checks
# =============================================================================


class TestConstants:
    def test_fitness_floor_is_60(self):
        assert GRADUATION_FITNESS_FLOOR == pytest.approx(60.0)

    def test_sortino_floor_is_0_5(self):
        assert GRADUATION_SORTINO_FLOOR == pytest.approx(0.5)

    def test_backtest_floor_is_30(self):
        assert GRADUATION_BACKTEST_FLOOR == 30
