"""
Tests for Pattern Validation Module.

Validates that patterns are correctly validated before database insertion.
"""

import math

import pytest

from src.Fast_Swarm.Validation.pattern_validator import (
    PatternValidationError,
    validate_condition_dict,
    validate_entry_conditions,
    validate_exit_conditions,
    validate_indicator_value,
    validate_llm_response,
    validate_pattern_dict,
)


class TestIndicatorValidation:
    """Test indicator bounds validation."""

    def test_valid_indicator_within_bounds(self):
        """Valid indicator values should pass."""
        is_valid, error = validate_indicator_value("rsi", 50.0)
        assert is_valid
        assert error == ""

        is_valid, error = validate_indicator_value("adx", 25.0)
        assert is_valid
        assert error == ""

        is_valid, error = validate_indicator_value("macd_line", -5.5)
        assert is_valid
        assert error == ""

    def test_invalid_indicator_out_of_bounds(self):
        """Indicator values outside bounds should fail."""
        is_valid, error = validate_indicator_value("rsi", 150.0)
        assert not is_valid
        assert "outside bounds [0.0, 100.0]" in error

        is_valid, error = validate_indicator_value("rsi", -10.0)
        assert not is_valid
        assert "outside bounds [0.0, 100.0]" in error

    def test_nan_indicator_rejected(self):
        """NaN indicator values should be rejected."""
        is_valid, error = validate_indicator_value("rsi", float("nan"))
        assert not is_valid
        assert "NaN/Infinity" in error

        is_valid, error = validate_indicator_value("rsi", float("inf"))
        assert not is_valid
        assert "NaN/Infinity" in error


class TestConditionValidation:
    """Test individual condition validation."""

    def test_valid_condition_structure(self):
        """Valid condition dict should pass."""
        condition = {"operator": ">", "indicator": "rsi", "value": 30.0}

        is_valid, error = validate_condition_dict(condition)
        assert is_valid
        assert error == ""

    def test_missing_required_field(self):
        """Conditions missing required fields should fail."""
        condition = {"operator": ">", "indicator": "rsi"}

        is_valid, error = validate_condition_dict(condition)
        assert not is_valid
        assert "missing required field" in error

    def test_invalid_operator(self):
        """Invalid operator should fail."""
        condition = {"operator": "invalid_op", "indicator": "rsi", "value": 30.0}

        is_valid, error = validate_condition_dict(condition)
        assert not is_valid
        assert "Invalid operator" in error

    def test_invalid_indicator_value(self):
        """Invalid indicator value should fail."""
        condition = {"operator": ">", "indicator": "rsi", "value": 150.0}

        is_valid, error = validate_condition_dict(condition)
        assert not is_valid
        assert "outside bounds [0.0, 100.0]" in error


class TestEntryConditionsValidation:
    """Test entry conditions validation."""

    def test_empty_entry_conditions_rejected(self):
        """Empty entry conditions should be rejected."""
        is_valid, error = validate_entry_conditions([])
        assert not is_valid
        assert "cannot be empty" in error

    def test_valid_entry_conditions(self):
        """Valid entry conditions should pass."""
        conditions = [
            {"operator": ">", "indicator": "rsi", "value": 30.0},
            {"operator": "<", "indicator": "rsi_14", "value": 70.0},
        ]

        is_valid, error = validate_entry_conditions(conditions)
        assert is_valid
        assert error == ""

    def test_invalid_entry_condition(self):
        """Invalid entry condition should fail."""
        conditions = [{"operator": "invalid", "indicator": "rsi", "value": 30.0}]

        is_valid, error = validate_entry_conditions(conditions)
        assert not is_valid
        assert "Invalid operator" in error


class TestExitConditionsValidation:
    """Test exit conditions validation."""

    def test_empty_exit_conditions_accepted(self):
        """Empty exit conditions should be accepted (optional)."""
        is_valid, error = validate_exit_conditions([])
        assert is_valid
        assert error == ""

    def test_valid_exit_conditions(self):
        """Valid exit conditions should pass."""
        conditions = [{"operator": ">=", "indicator": "pnl_pct", "value": 5.0}]

        is_valid, error = validate_exit_conditions(conditions)
        assert is_valid
        assert error == ""

    def test_invalid_exit_condition(self):
        """Invalid exit condition should fail."""
        conditions = [{"operator": "invalid", "indicator": "pnl_pct", "value": 5.0}]

        is_valid, error = validate_exit_conditions(conditions)
        assert not is_valid
        assert "Invalid operator" in error


class TestPatternDictValidation:
    """Test complete pattern dictionary validation."""

    def test_valid_pattern_long(self):
        """Valid long pattern should pass."""
        pattern = {
            "pattern_id": "test_pattern_1",
            "direction": "long",
            "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
            "exit_conditions": [{"operator": ">=", "indicator": "pnl_pct", "value": 5.0}],
            "weight": 1.0,
            "match_threshold": 0.6,
        }

        is_valid, error = validate_pattern_dict(pattern)
        assert is_valid
        assert error == ""

    def test_valid_pattern_short(self):
        """Valid short pattern should pass."""
        pattern = {
            "pattern_id": "test_pattern_2",
            "direction": "short",
            "entry_conditions": [{"operator": "<", "indicator": "rsi", "value": 70.0}],
            "weight": 1.5,
        }

        is_valid, error = validate_pattern_dict(pattern)
        assert is_valid
        assert error == ""

    def test_missing_required_field(self):
        """Pattern missing required field should fail."""
        pattern = {"direction": "long", "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}]}

        is_valid, error = validate_pattern_dict(pattern)
        assert not is_valid
        assert "missing required field" in error

    def test_invalid_direction(self):
        """Invalid direction should fail."""
        pattern = {
            "pattern_id": "test_pattern_3",
            "direction": "invalid_direction",
            "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
        }

        is_valid, error = validate_pattern_dict(pattern)
        assert not is_valid
        assert "Invalid direction" in error

    def test_weight_out_of_bounds(self):
        """Weight outside [0, 10] should fail."""
        pattern = {
            "pattern_id": "test_pattern_4",
            "direction": "long",
            "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
            "weight": 15.0,
        }

        is_valid, error = validate_pattern_dict(pattern)
        assert not is_valid
        assert "Weight must be [0, 10]" in error

    def test_invalid_condition_in_entry(self):
        """Invalid condition in entry_conditions should fail."""
        pattern = {
            "pattern_id": "test_pattern_5",
            "direction": "long",
            "entry_conditions": [{"operator": "invalid", "indicator": "rsi", "value": 30.0}],
        }

        is_valid, error = validate_pattern_dict(pattern)
        assert not is_valid
        assert "Entry condition" in error

    def test_invalid_match_threshold(self):
        """Match threshold outside [0, 1] should fail."""
        pattern = {
            "pattern_id": "test_pattern_6",
            "direction": "long",
            "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
            "match_threshold": 1.5,
        }

        is_valid, error = validate_pattern_dict(pattern)
        assert not is_valid
        assert "Match threshold must be [0, 1]" in error


class TestLLMResponseValidation:
    """Test LLM response validation."""

    def test_valid_llm_response(self):
        """Valid LLM response should pass."""
        llm_json = {
            "patterns": [
                {
                    "pattern_id": "llm_pattern_1",
                    "direction": "long",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                }
            ]
        }

        is_valid, error, patterns = validate_llm_response(llm_json)
        assert is_valid
        assert error == ""
        assert len(patterns) == 1

    def test_missing_patterns_key(self):
        """LLM response missing 'patterns' key should fail."""
        llm_json = {"other_key": "value"}

        is_valid, error, patterns = validate_llm_response(llm_json)
        assert not is_valid
        assert "missing 'patterns' key" in error

    def test_patterns_not_list(self):
        """'patterns' not a list should fail."""
        llm_json = {"patterns": "not a list"}

        is_valid, error, patterns = validate_llm_response(llm_json)
        assert not is_valid
        assert "must be a list" in error

    def test_invalid_pattern_in_llm_response(self):
        """Invalid pattern in LLM response should fail."""
        llm_json = {
            "patterns": [
                {
                    "pattern_id": "llm_pattern_2",
                    "direction": "invalid",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                }
            ]
        }

        is_valid, error, patterns = validate_llm_response(llm_json)
        assert not is_valid
        assert "Invalid direction" in error
        assert len(patterns) == 0
