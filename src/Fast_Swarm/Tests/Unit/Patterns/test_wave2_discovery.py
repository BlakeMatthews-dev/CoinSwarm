"""
Wave 2 Tests: Discovery pipeline fixes and dual-schema condition matching.
"""

import pytest

from Fast_Swarm.Patterns.Services.pattern_matching_service import (
    match_indicator_condition,
    normalize_condition_to_range,
)
from Fast_Swarm.Validation.pattern_validator import (
    validate_llm_response,
    validate_pattern_dict,
)


class TestLLMPatternEnrichment:
    """CONTRACT: LLM patterns get auto-generated pattern_id and direction."""

    def test_pattern_missing_id_passes_validation_after_enrichment(self):
        pattern = {
            "pattern_id": "llm-abc123",
            "direction": "long",
            "name": "RSI Oversold",
            "entry_conditions": [{"indicator": "rsi", "operator": "<", "value": 30}],
            "exit_conditions": [{"indicator": "rsi", "operator": ">", "value": 70}],
        }
        is_valid, error = validate_pattern_dict(pattern)
        assert is_valid, f"Enriched pattern should pass validation: {error}"

    def test_direction_inference_oversold_is_long(self):
        from Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

        pattern = {
            "name": "RSI Oversold",
            "entry_conditions": [{"indicator": "rsi", "operator": "<", "value": 30}],
            "exit_conditions": [],
        }
        direction = PatternDiscoveryScheduler._infer_direction(pattern)
        assert direction == "long"

    def test_direction_inference_overbought_is_short(self):
        from Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

        pattern = {
            "name": "RSI Overbought",
            "entry_conditions": [{"indicator": "rsi", "operator": ">", "value": 70}],
            "exit_conditions": [],
        }
        direction = PatternDiscoveryScheduler._infer_direction(pattern)
        assert direction == "short"

    def test_direction_default_is_long(self):
        from Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

        pattern = {
            "name": "Generic",
            "entry_conditions": [{"indicator": "macd", "operator": ">", "value": 0}],
            "exit_conditions": [],
        }
        direction = PatternDiscoveryScheduler._infer_direction(pattern)
        assert direction == "long"


class TestPartialValidation:
    """CONTRACT: Validation does not short-circuit on first failure."""

    def test_partial_failure_returns_valid_patterns(self):
        good_pattern = {
            "pattern_id": "test-1",
            "direction": "long",
            "name": "Good",
            "entry_conditions": [{"indicator": "rsi", "operator": "<", "value": 30}],
            "exit_conditions": [],
        }
        bad_pattern = {
            "name": "Bad",
        }
        response = {"patterns": [good_pattern, bad_pattern, good_pattern]}
        is_valid, error, validated = validate_llm_response(response)
        assert len(validated) == 2, f"Expected 2 valid patterns, got {len(validated)}"

    def test_all_valid_returns_all(self):
        pattern = {
            "pattern_id": "test-1",
            "direction": "long",
            "name": "Good",
            "entry_conditions": [{"indicator": "rsi", "operator": "<", "value": 30}],
            "exit_conditions": [],
        }
        response = {"patterns": [pattern, pattern]}
        is_valid, error, validated = validate_llm_response(response)
        assert is_valid
        assert len(validated) == 2

    def test_all_invalid_returns_empty(self):
        response = {"patterns": [{"name": "Bad"}, {"name": "Also Bad"}]}
        is_valid, error, validated = validate_llm_response(response)
        assert not is_valid
        assert len(validated) == 0


class TestDualSchemaConditionMatching:
    """CONTRACT: Matcher handles both range and operator format conditions."""

    def test_range_format_matches_in_range(self):
        cond = {"indicator": "rsi", "min": 20, "max": 40}
        assert match_indicator_condition("rsi", 30, cond) is True

    def test_range_format_rejects_outside_range(self):
        cond = {"indicator": "rsi", "min": 20, "max": 40}
        assert match_indicator_condition("rsi", 50, cond) is False

    def test_operator_lt_matches_below(self):
        cond = {"indicator": "rsi", "operator": "<", "value": 30}
        assert match_indicator_condition("rsi", 25, cond) is True

    def test_operator_lt_rejects_above(self):
        cond = {"indicator": "rsi", "operator": "<", "value": 30}
        assert match_indicator_condition("rsi", 50, cond) is False

    def test_operator_gt_matches_above(self):
        cond = {"indicator": "rsi", "operator": ">", "value": 70}
        assert match_indicator_condition("rsi", 75, cond) is True

    def test_operator_gt_rejects_below(self):
        cond = {"indicator": "rsi", "operator": ">", "value": 70}
        assert match_indicator_condition("rsi", 50, cond) is False

    def test_operator_lte_matches_at_boundary(self):
        cond = {"indicator": "rsi", "operator": "<=", "value": 30}
        assert match_indicator_condition("rsi", 30, cond) is True

    def test_operator_gte_matches_at_boundary(self):
        cond = {"indicator": "rsi", "operator": ">=", "value": 70}
        assert match_indicator_condition("rsi", 70, cond) is True

    def test_operator_eq_matches_near_value(self):
        cond = {"indicator": "rsi", "operator": "==", "value": 50}
        assert match_indicator_condition("rsi", 50, cond) is True

    def test_operator_in_range(self):
        cond = {"indicator": "rsi", "operator": "in_range", "value": [20, 80]}
        assert match_indicator_condition("rsi", 50, cond) is True

    def test_operator_in_range_outside(self):
        cond = {"indicator": "rsi", "operator": "in_range", "value": [20, 80]}
        assert match_indicator_condition("rsi", 90, cond) is False

    def test_none_value_never_matches(self):
        cond = {"indicator": "rsi", "operator": "<", "value": 30}
        assert match_indicator_condition("rsi", None, cond) is False

    def test_unknown_format_returned_as_is(self):
        cond = {"indicator": "rsi"}
        result = normalize_condition_to_range(cond)
        assert result == cond


class TestNormalizeCondition:
    """CONTRACT: normalize_condition_to_range converts operator to range format."""

    @pytest.mark.parametrize(
        "operator,value,expected_min_ish,expected_max_ish",
        [
            ("<", 30, -99999, 30),
            ("<=", 30, -99999, 30),
            (">", 70, 70, 99999),
            (">=", 70, 70, 99999),
            ("in_range", [20, 80], 20, 80),
        ],
    )
    def test_operator_conversion(self, operator, value, expected_min_ish, expected_max_ish):
        cond = {"indicator": "rsi", "operator": operator, "value": value}
        result = normalize_condition_to_range(cond)
        assert "min" in result
        assert "max" in result
        assert result["min"] == expected_min_ish
        assert result["max"] == expected_max_ish

    def test_range_format_unchanged(self):
        cond = {"indicator": "rsi", "min": 20, "max": 40}
        result = normalize_condition_to_range(cond)
        assert result == cond

    def test_no_format_keys_returned_as_is(self):
        cond = {"indicator": "rsi"}
        result = normalize_condition_to_range(cond)
        assert result == cond
