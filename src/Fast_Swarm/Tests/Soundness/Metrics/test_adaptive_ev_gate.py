"""
Soundness tests: sample-size-aware EV gate.

Validates that the ev_gate() function correctly adjusts its threshold
based on trade count — preventing culling of real edges on small samples.

AC: 2.1 - 2.8 from docs/PROFITABILITY_SPECS.md
"""

import math
import pytest

from Fast_Swarm.Agents.Services.fitness_service import ev_gate


# ---------------------------------------------------------------------------
# Threshold boundary tests
# ---------------------------------------------------------------------------

class TestEvGateThresholds:
    """Each sample-size tier must enforce its own EV threshold."""

    # --- n < 20 (very tiny sample: threshold = 2.0%) ---

    def test_tiny_sample_ev_below_threshold_blocked(self):
        """AC-2.1: n=10, ev=1.9 blocked (below 2.0% threshold)."""
        assert ev_gate(1.9, n_trades=10) is False

    def test_tiny_sample_ev_at_threshold_passes(self):
        """AC-2.1: n=10, ev=2.0 passes."""
        assert ev_gate(2.0, n_trades=10) is True

    def test_tiny_sample_ev_above_threshold_passes(self):
        """n=15, ev=5.0 passes."""
        assert ev_gate(5.0, n_trades=15) is True

    def test_tiny_sample_zero_ev_blocked(self):
        """n=1, ev=0.0 blocked."""
        assert ev_gate(0.0, n_trades=1) is False

    def test_tiny_sample_n19_boundary(self):
        """n=19 is still tiny (< 20): threshold 2.0%."""
        assert ev_gate(1.99, n_trades=19) is False
        assert ev_gate(2.0, n_trades=19) is True

    # --- 20 <= n < 50 (small sample: threshold = 1.0%) ---

    def test_small_sample_ev_below_threshold_blocked(self):
        """AC-2.2: n=30, ev=0.9 blocked (below 1.0%)."""
        assert ev_gate(0.9, n_trades=30) is False

    def test_small_sample_ev_at_threshold_passes(self):
        """n=20, ev=1.0 passes."""
        assert ev_gate(1.0, n_trades=20) is True

    def test_small_sample_n49_boundary(self):
        """n=49 is still small (< 50): threshold 1.0%."""
        assert ev_gate(0.99, n_trades=49) is False
        assert ev_gate(1.0, n_trades=49) is True

    # --- 50 <= n < 100 (medium sample: threshold = 0.5%) ---

    def test_medium_sample_ev_below_threshold_blocked(self):
        """AC-2.3: n=75, ev=0.4 blocked (below 0.5%)."""
        assert ev_gate(0.4, n_trades=75) is False

    def test_medium_sample_ev_at_threshold_passes(self):
        """n=50, ev=0.5 passes."""
        assert ev_gate(0.5, n_trades=50) is True

    def test_medium_sample_n99_boundary(self):
        """n=99 is medium (< 100): threshold 0.5%."""
        assert ev_gate(0.49, n_trades=99) is False
        assert ev_gate(0.5, n_trades=99) is True

    # --- n >= 100 (large sample: ev > 0.0) ---

    def test_large_sample_any_positive_ev_passes(self):
        """AC-2.4: n=100, ev=0.01 passes (original gate)."""
        assert ev_gate(0.01, n_trades=100) is True

    def test_large_sample_zero_ev_blocked(self):
        """n=500, ev=0.0 blocked (not strictly positive)."""
        assert ev_gate(0.0, n_trades=500) is False

    def test_large_sample_negative_ev_blocked(self):
        """n=1000, ev=-0.1 blocked."""
        assert ev_gate(-0.1, n_trades=1000) is False

    def test_large_sample_n100_exact_boundary(self):
        """n=100 uses large-sample rule (ev > 0.0 not >= 0.5)."""
        assert ev_gate(0.01, n_trades=100) is True
        assert ev_gate(0.0, n_trades=100) is False


# ---------------------------------------------------------------------------
# Non-finite EV always fails
# ---------------------------------------------------------------------------

class TestEvGateNonFinite:
    """NaN and Inf are always rejected regardless of n_trades."""

    def test_nan_fails_small_sample(self):
        assert ev_gate(float("nan"), n_trades=5) is False

    def test_nan_fails_large_sample(self):
        assert ev_gate(float("nan"), n_trades=500) is False

    def test_positive_inf_fails(self):
        assert ev_gate(float("inf"), n_trades=200) is False

    def test_negative_inf_fails(self):
        assert ev_gate(float("-inf"), n_trades=1) is False


# ---------------------------------------------------------------------------
# Monotonicity: threshold should relax as n grows
# ---------------------------------------------------------------------------

class TestEvGateMonotonicity:
    """A fixed EV that is borderline for a small n must pass at larger n."""

    def test_ev_1_5_fails_tiny_passes_small(self):
        """ev=1.5 fails tiny (needs 2.0) but passes small (needs 1.0)."""
        assert ev_gate(1.5, n_trades=10) is False
        assert ev_gate(1.5, n_trades=20) is True

    def test_ev_0_75_fails_small_passes_medium(self):
        """ev=0.75 fails small (needs 1.0) but passes medium (needs 0.5)."""
        assert ev_gate(0.75, n_trades=40) is False
        assert ev_gate(0.75, n_trades=50) is True

    def test_ev_0_1_fails_medium_passes_large(self):
        """ev=0.1 fails medium (needs 0.5) but passes large (needs >0.0)."""
        assert ev_gate(0.1, n_trades=90) is False
        assert ev_gate(0.1, n_trades=100) is True

    def test_threshold_strictly_decreasing(self):
        """
        The minimum EV required to pass should be non-increasing as n grows.
        Check representative values at each tier boundary.
        """
        # 2.0 passes all tiers at n=19, 20, 50, 100
        for n in [19, 20, 49, 50, 99, 100, 500]:
            assert ev_gate(2.0, n_trades=n) is True, f"ev=2.0 failed at n={n}"

    def test_negative_ev_always_blocked(self):
        """Negative EV is always blocked at any sample size."""
        for n in [1, 10, 20, 50, 100, 1000]:
            assert ev_gate(-0.01, n_trades=n) is False, f"negative ev passed at n={n}"


# ---------------------------------------------------------------------------
# Default n_trades parameter
# ---------------------------------------------------------------------------

class TestEvGateDefault:
    """Default n_trades=100 puts it in the large-sample regime."""

    def test_default_n_positive_ev_passes(self):
        assert ev_gate(0.1) is True

    def test_default_n_zero_ev_blocked(self):
        assert ev_gate(0.0) is False

    def test_default_n_negative_ev_blocked(self):
        assert ev_gate(-1.0) is False
