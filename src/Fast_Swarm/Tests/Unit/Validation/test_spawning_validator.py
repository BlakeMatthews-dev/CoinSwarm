"""
Tests for Spawning Validation Module.

Validates agent spawning correctness and generation tracking.
"""

import pytest

from src.Fast_Swarm.Validation.spawning_validator import (
    SpawningValidationError,
    validate_crossover_merge,
    validate_generation_tracking,
    validate_pattern_copy,
    validate_spawned_agent,
)


def make_full_traits(overrides=None):
    """Create a complete 22-key trait dictionary for testing."""
    base = {
        "risk_tolerance": 0.5,
        "volatility_seeking": 0.5,
        "hold_duration_bias": 0.5,
        "profit_target_greed": 0.5,
        "win_rate_preference": 0.5,
        "momentum_vs_reversion": 0.5,
        "entry_aggression": 0.5,
        "sentiment_weight": 0.5,
        "news_reactivity": 0.5,
        "sentiment_contrarian": 0.5,
        "funding_rate_sensitivity": 0.5,
        "correlation_awareness": 0.5,
        "drawdown_sensitivity": 0.5,
        "stop_loss_tightness": 0.5,
        "exit_aggression": 0.5,
        "loss_sizing": 0.5,
        "ai_accuracy": 0.5,
        "patience": 0.5,
        "adaptability": 0.5,
        "trend_following": 0.5,
        "mean_reversion": 0.5,
        "breakout_preference": 0.5,
        "volume_sensitivity": 0.5,
    }
    if overrides:
        base.update(overrides)
    return base


class TestGenerationTracking:
    """Test generation increment logic."""

    def test_correct_generation_increment(self):
        """Generation should increment by 1 from parent."""
        is_valid, error = validate_generation_tracking(2, 1)
        assert is_valid
        assert error == ""

        is_valid, error = validate_generation_tracking(5, 4)
        assert is_valid
        assert error == ""

    def test_generation_too_low(self):
        """Generation >= 1 should fail."""
        is_valid, error = validate_generation_tracking(0, 1)
        assert not is_valid
        assert "Generation must be >= 1" in error

        is_valid, error = validate_generation_tracking(-1, 1)
        assert not is_valid
        assert "Generation must be >= 1" in error

    def test_wrong_generation_increment(self):
        """Wrong increment should fail."""
        is_valid, error = validate_generation_tracking(5, 3)
        assert not is_valid
        assert "Generation increment error" in error

        is_valid, error = validate_generation_tracking(2, 5)
        assert not is_valid
        assert "Generation increment error" in error


class TestCrossoverMerge:
    """Test crossover pattern merging."""

    def test_perfect_crossover_merge(self):
        """Perfect union of parent patterns should pass."""
        parent_a_patterns = [
            {"pattern_id": "p1", "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}]},
            {"pattern_id": "p2"},
        ]

        parent_b_patterns = [
            {"pattern_id": "p3", "entry_conditions": [{"operator": "<", "indicator": "rsi_14", "value": 70.0}]},
            {"pattern_id": "p4"},
        ]

        child_patterns = [{"pattern_id": "p1"}, {"pattern_id": "p2"}, {"pattern_id": "p3"}, {"pattern_id": "p4"}]

        is_valid, error = validate_crossover_merge(child_patterns, parent_a_patterns, parent_b_patterns)
        assert is_valid
        assert error == ""

    def test_crossover_missing_patterns(self):
        """Crossover missing too many parent patterns should fail."""
        parent_a_patterns = [
            {"pattern_id": "p1"},
            {"pattern_id": "p2"},
            {"pattern_id": "p3"},
            {"pattern_id": "p4"},
            {"pattern_id": "p5"},
            {"pattern_id": "p6"},
            {"pattern_id": "p7"},
        ]

        parent_b_patterns = [
            {"pattern_id": "p8"},
            {"pattern_id": "p9"},
        ]

        child_patterns = [
            {"pattern_id": "p1"},
            {"pattern_id": "p2"},
        ]

        is_valid, error = validate_crossover_merge(child_patterns, parent_a_patterns, parent_b_patterns)
        assert not is_valid
        assert "missing" in error and "expected patterns" in error


class TestPatternCopy:
    """Test clone pattern copying."""

    def test_perfect_pattern_copy(self):
        """Exact copy of parent patterns should pass."""
        parent_patterns = [
            {"pattern_id": "p1", "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}]},
            {"pattern_id": "p2"},
        ]

        child_patterns = [
            {"pattern_id": "p1", "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}]},
            {"pattern_id": "p2"},
        ]

        is_valid, error = validate_pattern_copy(child_patterns, parent_patterns)
        assert is_valid
        assert error == ""

    def test_pattern_copy_missing_pattern(self):
        """Clone missing a parent pattern should fail."""
        parent_patterns = [{"pattern_id": "p1"}, {"pattern_id": "p2"}, {"pattern_id": "p3"}]

        child_patterns = [{"pattern_id": "p1"}, {"pattern_id": "p2"}]

        is_valid, error = validate_pattern_copy(child_patterns, parent_patterns)
        assert not is_valid
        assert "Pattern copy mismatch" in error

    def test_pattern_copy_wrong_format(self):
        """Clone with wrong format should fail."""
        parent_patterns = ["p1", "p2"]

        child_patterns = ["p1", "wrong_format"]

        is_valid, error = validate_pattern_copy(child_patterns, parent_patterns)
        assert not is_valid
        assert "Pattern copy mismatch" in error


class TestSpawnedAgentValidation:
    """Test complete agent validation."""

    def test_valid_agent_dict(self):
        """Valid agent dict should pass."""
        agent = {
            "agent_id": "test_agent_1",
            "name": "Test Agent",
            "generation": 1,
            "traits": make_full_traits(),
            "assigned_patterns": [
                {"pattern_id": "p1", "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}]}
            ],
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert is_valid
        assert error == ""

    def test_missing_agent_id(self):
        """Agent missing agent_id should fail."""
        agent = {
            "name": "Test Agent",
            "generation": 1,
            "traits": make_full_traits(),
            "assigned_patterns": [],
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "missing required field: agent_id" in error

    def test_missing_traits(self):
        """Agent missing traits should fail."""
        agent = {
            "agent_id": "test_agent_2",
            "name": "Test Agent",
            "generation": 1,
            "assigned_patterns": [],
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "missing required field: traits" in error

    def test_traits_not_dict(self):
        """Traits not a dict should fail."""
        agent = {
            "agent_id": "test_agent_3",
            "name": "Test Agent",
            "generation": 1,
            "traits": "not a dict",
            "assigned_patterns": [],
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "must be dict with 22 keys" in error

    def test_trait_nan_value(self):
        """Trait with NaN value should fail."""
        agent = {
            "agent_id": "test_agent_4",
            "name": "Test Agent",
            "generation": 1,
            "traits": make_full_traits({"risk_tolerance": float("nan")}),
            "assigned_patterns": [],
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "NaN/Infinity" in error

    def test_trait_out_of_bounds(self):
        """Trait outside [0, 1] should fail."""
        agent = {
            "agent_id": "test_agent_5",
            "name": "Test Agent",
            "generation": 1,
            "traits": make_full_traits({"risk_tolerance": 1.5}),
            "assigned_patterns": [],
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "out of bounds [0, 1]" in error

    def test_traits_wrong_count(self):
        """Agent with wrong trait count should fail."""
        agent = {
            "agent_id": "test_agent_6",
            "name": "Test Agent",
            "generation": 1,
            "traits": {"risk_tolerance": 0.5},
            "assigned_patterns": [],
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "22 keys" in error

    def test_assigned_patterns_not_list(self):
        """assigned_patterns not a list should fail."""
        agent = {
            "agent_id": "test_agent_7",
            "name": "Test Agent",
            "generation": 1,
            "traits": make_full_traits(),
            "assigned_patterns": "not a list",
            "trading_philosophy": "Test philosophy",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "must be a list" in error

    def test_empty_philosophy(self):
        """Empty trading_philosophy should fail."""
        agent = {
            "agent_id": "test_agent_8",
            "name": "Test Agent",
            "generation": 1,
            "traits": make_full_traits(),
            "assigned_patterns": [],
            "trading_philosophy": "",
        }

        is_valid, error = validate_spawned_agent(agent)
        assert not is_valid
        assert "non-empty string" in error
