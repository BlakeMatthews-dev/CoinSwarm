"""
Unit tests for slippage hardening — Task 2.5

EDD red phase: written before implementation.
Validates: regime-conditional thresholds, warn-not-reverse contract,
abort_next_entry cooldown at 2x threshold.
"""

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_service():
    from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

    return AgentLiveTradingService(api_key="k", api_secret="s", use_sandbox=True)


# ---------------------------------------------------------------------------
# get_regime_slippage_threshold
# ---------------------------------------------------------------------------


class TestRegimeSlippageThreshold:
    def test_function_exists_in_validator(self):
        from Fast_Swarm.Validation import live_trading_validator

        assert hasattr(live_trading_validator, "get_regime_slippage_threshold"), (
            "live_trading_validator must expose get_regime_slippage_threshold()"
        )

    def test_stable_regime_returns_0_15(self):
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold

        pct = get_regime_slippage_threshold("stable")
        assert pct == pytest.approx(0.15)

    def test_bull_regime_returns_0_15(self):
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold

        pct = get_regime_slippage_threshold("bull")
        assert pct == pytest.approx(0.15)

    def test_neutral_regime_returns_0_25(self):
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold

        pct = get_regime_slippage_threshold("neutral")
        assert pct == pytest.approx(0.25)

    def test_crash_regime_returns_0_50(self):
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold

        pct = get_regime_slippage_threshold("crash")
        assert pct == pytest.approx(0.50)

    def test_bear_regime_returns_0_50(self):
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold

        pct = get_regime_slippage_threshold("bear")
        assert pct == pytest.approx(0.50)

    def test_unknown_regime_returns_default(self):
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold

        pct = get_regime_slippage_threshold("unknown_xyz")
        assert isinstance(pct, float)
        assert pct > 0.0

    def test_all_thresholds_positive(self):
        from Fast_Swarm.Validation.live_trading_validator import get_regime_slippage_threshold

        for regime in ("stable", "bull", "neutral", "bear", "crash", "unknown"):
            pct = get_regime_slippage_threshold(regime)
            assert pct > 0.0, f"Threshold for {regime!r} must be > 0"


# ---------------------------------------------------------------------------
# validate_slippage uses regime threshold
# ---------------------------------------------------------------------------


class TestValidateSlippageRegimeTiered:
    def test_validate_slippage_accepts_regime_kwarg(self):
        """validate_slippage must accept an optional regime keyword argument."""
        from Fast_Swarm.Validation.live_trading_validator import validate_slippage

        ok, msg = validate_slippage(
            fill_price=50050.0,
            requested_price=50000.0,
            regime="stable",
        )
        assert isinstance(ok, bool)

    def test_stable_regime_flags_0_20_pct(self):
        """0.20% slippage must be flagged in stable regime (threshold 0.15%)."""
        from Fast_Swarm.Validation.live_trading_validator import validate_slippage

        fill = 50000.0 * 1.002  # +0.20%
        ok, msg = validate_slippage(fill_price=fill, requested_price=50000.0, regime="stable")
        assert ok is False, "0.20% slippage must exceed 0.15% stable threshold"

    def test_crash_regime_allows_0_30_pct(self):
        """0.30% slippage must be within tolerance in crash regime (threshold 0.50%)."""
        from Fast_Swarm.Validation.live_trading_validator import validate_slippage

        fill = 50000.0 * 1.003  # +0.30%
        ok, msg = validate_slippage(fill_price=fill, requested_price=50000.0, regime="crash")
        assert ok is True, "0.30% slippage must be within 0.50% crash threshold"

    def test_warn_not_reverse_contract_preserved(self):
        """validate_slippage must always return (bool, str) — never raise, never reverse."""
        from Fast_Swarm.Validation.live_trading_validator import validate_slippage

        result = validate_slippage(fill_price=49000.0, requested_price=50000.0, regime="stable")
        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], bool)
        assert isinstance(result[1], str)


# ---------------------------------------------------------------------------
# abort_next_entry cooldown in service
# ---------------------------------------------------------------------------


class TestAbortNextEntryCooldown:
    def test_service_has_abort_next_entry_method(self):
        svc = _make_service()
        assert hasattr(svc, "_check_slippage_abort"), (
            "Service must expose _check_slippage_abort(agent_id, slippage_pct, regime)"
        )

    def test_excessive_slippage_sets_cooldown(self):
        """2x the regime threshold must trigger abort_next_entry cooldown."""
        svc = _make_service()
        agent_id = "agent-x"

        # stable threshold is 0.15%; 2x = 0.30%; pass 0.40% slippage
        svc._check_slippage_abort(agent_id, slippage_pct=0.40, regime="stable")

        assert svc._is_entry_aborted(agent_id) is True, (
            "Agent should be in cooldown after excessive slippage"
        )

    def test_normal_slippage_does_not_set_cooldown(self):
        """Slippage within 2x threshold must not trigger cooldown."""
        svc = _make_service()
        agent_id = "agent-y"

        # stable threshold is 0.15%; pass 0.10% slippage (well below 2x = 0.30%)
        svc._check_slippage_abort(agent_id, slippage_pct=0.10, regime="stable")

        assert svc._is_entry_aborted(agent_id) is False, (
            "Agent must NOT be in cooldown for normal slippage"
        )

    def test_cooldown_expires_after_60s(self):
        """After 60 seconds the cooldown must expire."""
        import time

        svc = _make_service()
        agent_id = "agent-z"

        svc._check_slippage_abort(agent_id, slippage_pct=0.40, regime="stable")
        assert svc._is_entry_aborted(agent_id) is True

        # Manually backdate the abort timestamp by 61 seconds
        svc._abort_entry_until[agent_id] = time.monotonic() - 61

        assert svc._is_entry_aborted(agent_id) is False, (
            "Cooldown must expire after 60 seconds"
        )
