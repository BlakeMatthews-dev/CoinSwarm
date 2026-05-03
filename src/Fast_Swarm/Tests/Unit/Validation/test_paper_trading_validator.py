"""
Tests for Paper Trading Safety Module.

Validates SL/TP inversion, Kelly fraction, and circuit breaker safety.
"""

import pytest

from src.Fast_Swarm.Validation.paper_trading_validator import (
    PaperTradingValidationError,
    validate_circuit_breaker_threshold,
    validate_fallback_exit_conflicts,
    validate_kelly_fraction,
    validate_sl_tp_inversion,
)


class TestSLTPInversion:
    """Test stop-loss and take-profit inversion check."""

    def test_valid_sl_tp(self):
        """Valid SL/TP where TP > SL should pass."""
        is_valid, error = validate_sl_tp_inversion(5.0, 10.0)
        assert is_valid
        assert error == ""

    def test_sl_equals_tp(self):
        """SL equal to TP should fail (guaranteed no profit)."""
        is_valid, error = validate_sl_tp_inversion(5.0, 5.0)
        assert not is_valid
        assert "must be greater than" in error

    def test_tp_less_than_sl(self):
        """TP less than SL should fail (guaranteed loss)."""
        is_valid, error = validate_sl_tp_inversion(10.0, 5.0)
        assert not is_valid
        assert "must be greater than" in error

    def test_negative_sl(self):
        """Negative SL should fail."""
        is_valid, error = validate_sl_tp_inversion(-5.0, 10.0)
        assert not is_valid
        assert "must be positive" in error

    def test_negative_tp(self):
        """Negative TP should fail."""
        is_valid, error = validate_sl_tp_inversion(5.0, -10.0)
        assert not is_valid
        assert "must be positive" in error

    def test_non_numeric_sl(self):
        """Non-numeric SL should fail."""
        is_valid, error = validate_sl_tp_inversion("invalid", 10.0)
        assert not is_valid
        assert "must be numeric" in error


class TestKellyFractionValidation:
    """Test Kelly fraction validation."""

    def test_valid_kelly_within_bounds(self):
        """Valid Kelly fraction [0, 1] should pass."""
        is_valid, error, adjusted = validate_kelly_fraction(0.10, 10000.0)
        assert is_valid
        assert error == ""
        assert adjusted == 0.10

    def test_kelly_capped_at_25_percent(self):
        """Kelly > 25% should be capped."""
        is_valid, error, adjusted = validate_kelly_fraction(0.30, 10000.0)
        assert is_valid
        assert "capped" in error
        assert adjusted == 0.25

    def test_negative_kelly(self):
        """Negative Kelly should fail."""
        is_valid, error, adjusted = validate_kelly_fraction(-0.10, 10000.0)
        assert not is_valid
        assert "out of bounds [0, 1]" in error

    def test_kelly_nan(self):
        """Kelly NaN should fail."""
        is_valid, error, adjusted = validate_kelly_fraction(float("nan"), 10000.0)
        assert not is_valid
        assert "has NaN/Infinity" in error


class TestCircuitBreakerThreshold:
    """Test circuit breaker threshold validation."""

    def test_valid_threshold(self):
        """Valid threshold [15, 30] should pass."""
        is_valid, error = validate_circuit_breaker_threshold(20.0)
        assert is_valid
        assert error == ""

    def test_threshold_too_low(self):
        """Threshold < 15% should fail."""
        is_valid, error = validate_circuit_breaker_threshold(14.0)
        assert not is_valid
        assert "too strict (< 15%)" in error

    def test_threshold_too_high(self):
        """Threshold > 30% should fail."""
        is_valid, error = validate_circuit_breaker_threshold(35.0)
        assert not is_valid
        assert "too loose (> 30%)" in error

    def test_negative_threshold(self):
        """Negative threshold should fail."""
        is_valid, error = validate_circuit_breaker_threshold(-10.0)
        assert not is_valid
        assert "out of bounds [0, 50]" in error


class TestFallbackExitConflicts:
    """Test fallback exit conflict resolution."""

    def test_no_conflict(self):
        """No conflict when fallback thresholds > pattern thresholds."""
        is_valid, error = validate_fallback_exit_conflicts(8.0, -5.0, 10.0, -3.0)
        assert is_valid
        assert error == ""

    def test_fallback_tp_early_close(self):
        """Fallback TP closes before pattern TP should fail."""
        is_valid, error = validate_fallback_exit_conflicts(15.0, 8.0, 10.0, -3.0)
        assert not is_valid
        assert "closes before pattern TP" in error

    @pytest.mark.critical
    def test_fallback_both_early(self):
        """Fallback both early should fail."""
        is_valid, error = validate_fallback_exit_conflicts(
            pattern_exit_tp=15.0,  # Pattern TP (HIGHER)
            pattern_exit_sl=10.0,  # Pattern SL (LOOSE)
            fallback_tp=5.0,  # Fallback TP (LOWER - closes earlier)
            fallback_sl=3.0,  # Fallback SL (TIGHTER - closes earlier)
        )
        assert not is_valid
        assert "closes before pattern" in error

    def test_fallback_both_early_positional(self):
        """Fallback both early should fail (positional args)."""
        is_valid, error = validate_fallback_exit_conflicts(15.0, -5.0, 10.0, -2.0)
        assert not is_valid
        assert "closes before pattern" in error
