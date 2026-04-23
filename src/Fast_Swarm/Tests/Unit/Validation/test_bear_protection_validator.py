"""
Tests for Bear Protection Validation Module.

Validates that bear protection logic correctly triggers VETO power.
"""

import pytest

from src.Fast_Swarm.Validation.bear_protection_validator import (
    BearProtectionValidationError,
    validate_bear_protection_veto,
    validate_circuit_breaker_consistency,
    validate_defensive_trigger_calculation,
    validate_zscore_bounds,
)


class TestDefensiveTriggerCalculation:
    """Test defensive trigger calculation."""

    def test_bear_mode_both_conditions_met(self):
        """Both conditions met should trigger bear mode."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=-2.0,
            adx_14_jerk_zscore=-1.0,
            defensive_trigger=1,
        )
        assert is_valid
        assert error == ""

    def test_bull_mode_both_conditions_failed(self):
        """Neither condition met should not trigger bear mode."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=0.0,
            adx_14_jerk_zscore=0.0,
            defensive_trigger=0,
        )
        assert is_valid
        assert error == ""

    def test_one_condition_met_bear_mode(self):
        """Only one condition met should not trigger bear mode."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=-2.0,
            adx_14_jerk_zscore=0.0,
            defensive_trigger=0,
        )
        assert is_valid
        assert error == ""

    def test_defensive_trigger_mismatch(self):
        """defensive_trigger value mismatch should fail."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=-2.0,
            adx_14_jerk_zscore=-1.0,
            defensive_trigger=0,  # Should be 1
        )
        assert not is_valid
        assert "doesn't match expected=1" in error

    def test_reverse_mismatch(self):
        """defensive_trigger=1 when conditions not met should fail."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=0.0,
            adx_14_jerk_zscore=0.0,
            defensive_trigger=1,  # Should be 0
        )
        assert not is_valid
        assert "doesn't match expected=0" in error

    def test_invalid_defensive_trigger_value(self):
        """defensive_trigger=2 is invalid should fail."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=-2.0,
            adx_14_jerk_zscore=-1.0,
            defensive_trigger=2,
        )
        assert not is_valid
        assert "must be 0 or 1" in error

    def test_zscore_out_of_bounds_high(self):
        """Z-score > 5.0 should fail."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=6.0,
            adx_14_jerk_zscore=-1.0,
            defensive_trigger=0,
        )
        assert not is_valid
        assert "close_acceleration_zscore=6.0 out of bounds [-5.0, 5.0]" in error

    def test_zscore_out_of_bounds_low(self):
        """Z-score < -5.0 should fail."""
        is_valid, error = validate_defensive_trigger_calculation(
            close_acceleration_zscore=-6.0,
            adx_14_jerk_zscore=-1.0,
            defensive_trigger=0,
        )
        assert not is_valid
        assert "close_acceleration_zscore=-6.0 out of bounds [-5.0, 5.0]" in error

    def test_zscore_bounds_out_of_bounds_low(self):
        """Z-score < -5 should fail (validate_zscore_bounds)."""
        is_valid, error = validate_zscore_bounds(-6.0, "test_indicator")
        assert not is_valid
        assert "test_indicator zscore=-6.0 out of bounds [-5.0, 5.0]" in error


class TestBearProtectionVeto:
    """Test bear protection VETO power."""

    def test_bear_mode_with_position_should_force_exit(self):
        """Bear mode with position should force exit."""
        is_valid, error = validate_bear_protection_veto(
            defensive_trigger=1,
            has_position=True,
            action="force_close",
        )
        assert is_valid
        assert error == ""

    def test_bear_mode_with_position_wrong_action(self):
        """Bear mode with position but wrong action should fail."""
        is_valid, error = validate_bear_protection_veto(
            defensive_trigger=1,
            has_position=True,
            action="entry",
        )
        assert not is_valid
        assert "Must force exit" in error

    def test_bear_mode_without_position_should_block_entry(self):
        """Bear mode without position should block entry."""
        is_valid, error = validate_bear_protection_veto(
            defensive_trigger=1,
            has_position=False,
            action="block",
        )
        assert is_valid
        assert error == ""

    def test_bear_mode_without_position_allow_hold(self):
        """Bear mode without position should allow hold."""
        is_valid, error = validate_bear_protection_veto(
            defensive_trigger=1,
            has_position=False,
            action="hold",
        )
        assert is_valid
        assert error == ""

    def test_bear_mode_without_position_wrong_action(self):
        """Bear mode without position but wrong action should fail."""
        is_valid, error = validate_bear_protection_veto(
            defensive_trigger=1,
            has_position=False,
            action="exit",
        )
        assert not is_valid
        assert "Must block entry" in error

    def test_normal_mode_with_position_any_action_allowed(self):
        """Normal mode with position allows any action."""
        for action in ["entry", "exit", "hold"]:
            is_valid, error = validate_bear_protection_veto(
                defensive_trigger=0,
                has_position=True,
                action=action,
            )
            assert is_valid, error == ""

    def test_normal_mode_without_position_any_action_allowed(self):
        """Normal mode without position allows any action."""
        for action in ["entry", "exit", "hold", "block"]:
            is_valid, error = validate_bear_protection_veto(
                defensive_trigger=0,
                has_position=False,
                action=action,
            )
            assert is_valid, error == ""


class TestCircuitBreakerConsistency:
    """Test circuit breaker consistency."""

    def test_circuit_breaker_triggers_correctly(self):
        """Circuit breaker triggers at correct drawdown."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=True,
            current_balance=7500.0,
            peak_balance=10000.0,
        )
        assert is_valid
        assert error == ""

    def test_circuit_breaker_does_not_trigger_early(self):
        """Circuit breaker doesn't trigger before threshold."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=7600.0,
            peak_balance=10000.0,
        )
        assert is_valid
        assert error == ""

    def test_circuit_breaker_does_not_trigger_late(self):
        """Circuit breaker triggers at exact threshold."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=True,
            current_balance=7500.0,
            peak_balance=10000.0,
        )
        assert is_valid
        assert error == ""

    def test_circuit_breaker_inconsistent_trigger(self):
        """Circuit breaker triggers when it shouldn't should fail."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=True,
            current_balance=8000.0,
            peak_balance=10000.0,
        )
        assert not is_valid
        assert "Circuit breaker inconsistency: triggered=True, actual_drawdown=20.00%, threshold=25.0%" in error

    def test_circuit_breaker_inconsistent_no_trigger(self):
        """Circuit breaker doesn't trigger when it should should fail."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=7000.0,
            peak_balance=10000.0,
        )
        assert not is_valid
        assert "Circuit breaker inconsistency: triggered=False, actual_drawdown=30.00%, threshold=25.0%" in error


class TestZscoreBoundsValidation:
    """Test z-score bounds validation."""

    def test_valid_zscore(self):
        """Valid z-score should pass."""
        is_valid, error = validate_zscore_bounds(0.0, "test_indicator")
        assert is_valid
        assert error == ""

    def test_zscore_upper_bound(self):
        """Z-score at 5.0 should pass."""
        is_valid, error = validate_zscore_bounds(5.0, "test_indicator")
        assert is_valid
        assert error == ""

    def test_zscore_lower_bound(self):
        """Z-score at -5.0 should pass."""
        is_valid, error = validate_zscore_bounds(-5.0, "test_indicator")
        assert is_valid
        assert error == ""

    def test_zscore_too_high(self):
        """Z-score > 5.0 should fail."""
        is_valid, error = validate_zscore_bounds(6.0, "test_indicator")
        assert not is_valid
        assert "test_indicator zscore=6.0 out of bounds [-5.0, 5.0]" in error

    def test_zscore_too_low(self):
        """Z-score < -5.0 should fail."""
        is_valid, error = validate_zscore_bounds(-6.0, "test_indicator")
        assert not is_valid
        assert "test_indicator zscore=-6.0 out of bounds [-5.0, 5.0]" in error

    def test_zscore_nan_fails(self):
        """Z-score NaN should fail."""
        is_valid, error = validate_zscore_bounds(float("nan"), "test_indicator")
        assert not is_valid
        assert "has NaN/Infinity" in error

    def test_zscore_inf_fails(self):
        """Z-score Infinity should fail."""
        is_valid, error = validate_zscore_bounds(float("inf"), "test_indicator")
        assert not is_valid
        assert "has NaN/Infinity" in error

    def test_non_numeric_zscore_fails(self):
        """Non-numeric z-score should fail."""
        is_valid, error = validate_zscore_bounds("not a number", "test_indicator")
        assert not is_valid
        assert "must be numeric" in error


class TestCircuitBreakerInputs:
    """Test circuit breaker input validation."""

    def test_negative_peak_balance_fails(self):
        """Negative peak balance should fail."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=7500.0,
            peak_balance=-100.0,
        )
        assert not is_valid
        assert "peak_balance must be positive" in error

    def test_non_numeric_peak_balance_fails(self):
        """Non-numeric peak balance should fail."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=7500.0,
            peak_balance="not a number",
        )
        assert not is_valid
        assert "peak_balance must be numeric" in error

    def test_non_numeric_current_balance_fails(self):
        """Non-numeric current balance should fail."""
        is_valid, error = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance="not a number",
            peak_balance=10000.0,
        )
        assert not is_valid
        assert "current_balance must be numeric" in error
