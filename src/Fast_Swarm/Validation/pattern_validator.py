"""
Pattern Validation Module for CoinSwarm.

Validates patterns before database insert to prevent corrupt data.
"""

import math
from typing import Any


class PatternValidationError(Exception):
    """Raised when pattern validation fails."""

    pass


# =============================================================================
# Indicator Bounds
# =============================================================================

INDICATOR_BOUNDS = {
    # Oscillators [0, 100]
    "rsi": (0.0, 100.0),
    "rsi_7": (0.0, 100.0),
    "rsi_14": (0.0, 100.0),
    "rsi_21": (0.0, 100.0),
    "stoch_k": (0.0, 100.0),
    "stoch_d": (0.0, 100.0),
    # Momentum indicators
    "macd_line": (-100.0, 100.0),
    "macd_signal": (-100.0, 100.0),
    "macd_histogram": (-100.0, 100.0),
    # Trend indicators
    "adx": (0.0, 100.0),
    "plus_di": (0.0, 100.0),
    "minus_di": (0.0, 100.0),
    # Volatility indicators
    "atr": (0.0, 1000.0),
    "atr_pct": (0.0, 100.0),
    "natr": (0.0, 100.0),
    # Bollinger Bands
    "bb_upper": (0.0, 100000.0),
    "bb_lower": (0.0, 100000.0),
    "bb_middle": (0.0, 100000.0),
    "bb_pct": (-100.0, 100.0),
    # Volume indicators
    "obv": (-1000000000.0, 1000000000.0),
    "cmf": (-1.0, 1.0),
    "mfi": (0.0, 100.0),
    # Price ratios [0, 100 or percentage]
    "price_vs_ema_9_pct": (-100.0, 100.0),
    "price_vs_ema_21_pct": (-100.0, 100.0),
    # Derived indicators
    "close_acceleration_zscore": (-5.0, 5.0),
    "adx_14_jerk_zscore": (-5.0, 5.0),
    # Trading time indicators
    "hold_duration_hours": (0.0, 1000.0),
    # PnL indicators
    "pnl_pct": (-100.0, 100.0),
}


# =============================================================================
# Validation Functions
# =============================================================================


def validate_indicator_value(indicator: str, value: float) -> tuple[bool, str]:
    """
    Validate an indicator value is within physical bounds.

    Args:
        indicator: Indicator name
        value: Indicator value

    Returns:
        Tuple of (is_valid, error_message)
    """
    if indicator not in INDICATOR_BOUNDS:
        return False, f"Unknown indicator: {indicator}"

    min_val, max_val = INDICATOR_BOUNDS[indicator]

    # Check for NaN/Infinity
    if math.isnan(value) or math.isinf(value):
        return False, f"Indicator {indicator} has NaN/Infinity: {value}"

    # Check bounds
    if value < min_val or value > max_val:
        return False, f"Indicator {indicator}={value} outside bounds [{min_val}, {max_val}]"

    return True, ""


def validate_condition_dict(condition: dict[str, Any]) -> tuple[bool, str]:
    """
    Validate a single condition dictionary.

    Args:
        condition: Condition dict with operator, indicator, value

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(condition, dict):
        return False, "Condition must be a dictionary"

    # Check required fields
    required_fields = ["operator", "indicator", "value"]
    for field in required_fields:
        if field not in condition:
            return False, f"Condition missing required field: {field}"

    operator = condition.get("operator")
    indicator = condition.get("indicator")
    value = condition.get("value")

    # Validate operator
    valid_operators = [">", "<", ">=", "<=", "==", "!=", "in_range", "crosses_above", "crosses_below"]
    if operator not in valid_operators:
        return False, f"Invalid operator: {operator}"

    # Validate indicator value
    if isinstance(value, (int, float)):
        is_valid, error = validate_indicator_value(indicator, float(value))
        if not is_valid:
            return False, error

    return True, ""


def validate_entry_conditions(entry_conditions: list[dict[str, Any]]) -> tuple[bool, str]:
    """
    Validate all entry conditions.

    Args:
        entry_conditions: List of condition dicts

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not entry_conditions:
        return False, "Entry conditions cannot be empty"

    for i, condition in enumerate(entry_conditions):
        is_valid, error = validate_condition_dict(condition)
        if not is_valid:
            return False, f"Entry condition {i}: {error}"

    return True, ""


def validate_exit_conditions(exit_conditions: list[dict[str, Any]]) -> tuple[bool, str]:
    """
    Validate all exit conditions.

    Args:
        exit_conditions: List of condition dicts

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not exit_conditions:
        return True, ""  # Exit conditions are optional

    for i, condition in enumerate(exit_conditions):
        is_valid, error = validate_condition_dict(condition)
        if not is_valid:
            return False, f"Exit condition {i}: {error}"

    return True, ""


def validate_pattern_dict(pattern: dict[str, Any]) -> tuple[bool, str]:
    """
    Validate a complete pattern dictionary.

    Args:
        pattern: Pattern dict with all required fields

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check required top-level fields
    required_fields = ["pattern_id", "direction"]
    for field in required_fields:
        if field not in pattern:
            return False, f"Pattern missing required field: {field}"

    direction = pattern.get("direction")
    if direction not in ["long", "short"]:
        return False, f"Invalid direction: {direction}"

    # Validate entry conditions
    entry_conditions = pattern.get("entry_conditions", [])
    is_valid, error = validate_entry_conditions(entry_conditions)
    if not is_valid:
        return False, f"Entry conditions invalid: {error}"

    # Validate exit conditions (optional)
    exit_conditions = pattern.get("exit_conditions", [])
    is_valid, error = validate_exit_conditions(exit_conditions)
    if not is_valid:
        return False, f"Exit conditions invalid: {error}"

    # Validate weight (optional, [0, 10])
    weight = pattern.get("weight", 1.0)
    if not isinstance(weight, (int, float)) or weight < 0 or weight > 10:
        return False, f"Weight must be [0, 10], got: {weight}"

    # Validate confidence threshold (optional, [0, 1])
    match_threshold = pattern.get("match_threshold", 0.6)
    if not isinstance(match_threshold, (int, float)) or match_threshold < 0 or match_threshold > 1:
        return False, f"Match threshold must be [0, 1], got: {match_threshold}"

    return True, ""


# =============================================================================
# LLM Response Validation
# =============================================================================


def validate_llm_response(llm_json: dict[str, Any]) -> tuple[bool, str, list[dict[str, Any]]]:
    """
    Validate LLM-generated pattern response.

    Args:
        llm_json: Parsed JSON from LLM

    Returns:
        Tuple of (is_valid, error_message, validated_patterns)
    """
    # Check response is dict
    if not isinstance(llm_json, dict):
        return False, "LLM response must be a dictionary", []

    # Check for patterns key
    if "patterns" not in llm_json:
        return False, "LLM response missing 'patterns' key", []

    patterns = llm_json["patterns"]
    if not isinstance(patterns, list):
        return False, "'patterns' must be a list", []

    # Validate each pattern
    validated_patterns = []
    errors = []
    for i, pattern in enumerate(patterns):
        is_valid, error = validate_pattern_dict(pattern)
        if not is_valid:
            errors.append(f"Pattern {i}: {error}")
            continue

        validated_patterns.append(pattern)

    if errors and not validated_patterns:
        return False, "; ".join(errors), []
    if errors:
        return False, f"{len(errors)} pattern(s) failed: {'; '.join(errors[:3])}", validated_patterns
    return True, "", validated_patterns
