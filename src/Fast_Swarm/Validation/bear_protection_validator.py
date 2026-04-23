"""
Bear Protection Validation Module for CoinSwarm.

Validates that bear protection logic correctly blocks and exits positions during market stress.
"""

import math
from typing import Any, Dict, Tuple


class BearProtectionValidationError(Exception):
    """Raised when bear protection validation fails."""

    pass


# =============================================================================
# Constants
# =============================================================================

# Defensive trigger thresholds (from motion_derivative_service.py)
ACC_THRESHOLD = -1.5
ADX_JERK_THRESHOLD = -0.5

# Defensive trigger values
DEFENSIVE_INACTIVE = 0
DEFENSIVE_ACTIVE = 1

# Reasonable z-score bounds
MIN_ZSCORE = -5.0
MAX_ZSCORE = 5.0


# =============================================================================
# Validation Functions
# =============================================================================


def validate_defensive_trigger_calculation(
    close_acceleration_zscore: float,
    adx_14_jerk_zscore: float,
    defensive_trigger: int,
) -> Tuple[bool, str]:
    """
    Validate defensive trigger is calculated correctly.

    Spec: defensive_trigger should be 1 if both:
        - close_acceleration_zscore < -1.5 (rapid price deceleration)
        - adx_14_jerk_zscore < -0.5 (rapid ADX deceleration)

    Args:
        close_acceleration_zscore: z-score of price acceleration
        adx_14_jerk_zscore: z-score of ADX jerk (3rd derivative)
        defensive_trigger: Current defensive trigger value (0 or 1)

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate z-score bounds
    if not isinstance(close_acceleration_zscore, (int, float)):
        return False, f"close_acceleration_zscore must be numeric"

    if not isinstance(adx_14_jerk_zscore, (int, float)):
        return False, f"adx_14_jerk_zscore must be numeric"

    if close_acceleration_zscore < MIN_ZSCORE or close_acceleration_zscore > MAX_ZSCORE:
        return (
            False,
            f"close_acceleration_zscore={close_acceleration_zscore} out of bounds [{MIN_ZSCORE}, {MAX_ZSCORE}]",
        )

    if adx_14_jerk_zscore < MIN_ZSCORE or adx_14_jerk_zscore > MAX_ZSCORE:
        return False, f"adx_14_jerk_zscore={adx_14_jerk_zscore} out of bounds [{MIN_ZSCORE}, {MAX_ZSCORE}]"

    # Validate defensive trigger value
    if defensive_trigger not in (DEFENSIVE_INACTIVE, DEFENSIVE_ACTIVE):
        return False, f"defensive_trigger must be 0 or 1, got {defensive_trigger}"

    # Check if trigger calculation is correct
    expected_trigger = (
        1 if (close_acceleration_zscore < ACC_THRESHOLD and adx_14_jerk_zscore < ADX_JERK_THRESHOLD) else 0
    )

    if defensive_trigger != expected_trigger:
        return False, (
            f"defensive_trigger={defensive_trigger} doesn't match expected={expected_trigger} "
            f"(acc_zscore={close_acceleration_zscore}, adx_jerk_zscore={adx_14_jerk_zscore})"
        )

    return True, ""


def validate_bear_protection_veto(
    defensive_trigger: int,
    has_position: bool,
    action: str,
) -> Tuple[bool, str]:
    """
    Validate bear protection correctly applies VETO power.

    Spec:
        - If defensive_trigger=1 and has_position=True, should force exit
        - If defensive_trigger=1 and has_position=False, should block entry
        - If defensive_trigger=0, should allow both entry and exit

    Args:
        defensive_trigger: Current defensive trigger value (0 or 1)
        has_position: Whether agent has open position
        action: Trading action ("entry", "exit", "hold")

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate defensive trigger value
    if defensive_trigger not in (DEFENSIVE_INACTIVE, DEFENSIVE_ACTIVE):
        return False, f"defensive_trigger must be 0 or 1, got {defensive_trigger}"

    # Validate bear protection logic
    if defensive_trigger == DEFENSIVE_ACTIVE:
        # Bear mode is active
        if has_position and action not in ("exit", "force_close"):
            return False, f"Must force exit during bear mode with position, got action={action}"
        elif not has_position and action not in ("block", "hold"):
            return False, f"Must block entry during bear mode, got action={action}"

    # If defensive_trigger is inactive, any action is allowed
    return True, ""


def validate_circuit_breaker_consistency(
    max_drawdown_pct: float,
    circuit_breaker_triggered: bool,
    current_balance: float,
    peak_balance: float,
) -> Tuple[bool, str]:
    """
    Validate circuit breaker triggers at correct drawdown level.

    Spec: Circuit breaker should trigger when drawdown > 25%.

    Args:
        max_drawdown_pct: Maximum allowed drawdown percentage
        circuit_breaker_triggered: Whether circuit breaker was triggered
        current_balance: Current account balance
        peak_balance: Historical peak balance

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Validate drawdown calculation
    if not isinstance(max_drawdown_pct, (int, float)):
        return False, f"max_drawdown_pct must be numeric"

    if not isinstance(current_balance, (int, float)):
        return False, f"current_balance must be numeric"

    if not isinstance(peak_balance, (int, float)):
        return False, f"peak_balance must be numeric"

    if peak_balance <= 0:
        return False, f"peak_balance must be positive"

    # Calculate actual drawdown
    if peak_balance > 0:
        actual_drawdown_pct = ((peak_balance - current_balance) / peak_balance) * 100
    else:
        return False, f"Cannot calculate drawdown with peak_balance={peak_balance}"

    # Validate circuit breaker trigger matches drawdown
    should_trigger = actual_drawdown_pct >= max_drawdown_pct

    if circuit_breaker_triggered != should_trigger:
        return False, (
            f"Circuit breaker inconsistency: triggered={circuit_breaker_triggered}, "
            f"actual_drawdown={actual_drawdown_pct:.2f}%, threshold={max_drawdown_pct}%"
        )

    return True, ""


def validate_zscore_bounds(zscore: float, indicator_name: str) -> Tuple[bool, str]:
    """
    Validate z-score is within reasonable bounds.

    Spec: Z-scores should be in [-5, 5] range for most indicators.

    Args:
        zscore: Z-score value
        indicator_name: Name of the indicator (for error messages)

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(zscore, (int, float)):
        return False, f"{indicator_name} zscore must be numeric"

    if math.isnan(zscore) or math.isinf(zscore):
        return False, f"{indicator_name} zscore has NaN/Infinity: {zscore}"

    if zscore < MIN_ZSCORE or zscore > MAX_ZSCORE:
        return False, f"{indicator_name} zscore={zscore} out of bounds [{MIN_ZSCORE}, {MAX_ZSCORE}]"

    return True, ""
