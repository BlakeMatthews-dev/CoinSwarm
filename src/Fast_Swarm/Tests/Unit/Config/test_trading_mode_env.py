"""
Unit tests for Fast_Swarm.Config.trading_mode

EDD red phase: these tests are written before the implementation exists.
All assertions below describe the REQUIRED behavior of the new module.
"""

import os
from unittest.mock import patch

import pytest

# ---------------------------------------------------------------------------
# Module import helper
# ---------------------------------------------------------------------------

try:
    import Fast_Swarm.Config.trading_mode as _tm_mod

    TradingExecutionMode = _tm_mod.TradingExecutionMode
    resolve_trading_mode = _tm_mod.resolve_trading_mode
    get_use_sandbox = _tm_mod.get_use_sandbox
    get_trading_endpoint = _tm_mod.get_trading_endpoint
    assert_live_preconditions = _tm_mod.assert_live_preconditions
    enable_live_runtime_gate = _tm_mod.enable_live_runtime_gate
    disable_live_runtime_gate = _tm_mod.disable_live_runtime_gate
except ModuleNotFoundError:
    pytest.skip(
        "Fast_Swarm.Config.trading_mode not yet implemented",
        allow_module_level=True,
    )

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_CLEAN_ENV: dict[str, str] = {}  # all env vars cleared when passed to patch.dict(clear=True)


def _env(**kwargs: str) -> dict[str, str]:
    return dict(kwargs)


# ---------------------------------------------------------------------------
# TradingExecutionMode enum
# ---------------------------------------------------------------------------


class TestTradingExecutionModeEnum:
    def test_has_paper_member(self):
        assert hasattr(TradingExecutionMode, "PAPER")

    def test_has_sandbox_member(self):
        assert hasattr(TradingExecutionMode, "SANDBOX")

    def test_has_live_member(self):
        assert hasattr(TradingExecutionMode, "LIVE")

    def test_values_are_strings(self):
        for member in TradingExecutionMode:
            assert isinstance(member.value, str)


# ---------------------------------------------------------------------------
# resolve_trading_mode()
# ---------------------------------------------------------------------------


class TestResolveTradingMode:
    def test_paper_mode_no_env(self):
        """Absent env var defaults to paper."""
        with patch.dict(os.environ, _CLEAN_ENV, clear=True):
            assert resolve_trading_mode() == TradingExecutionMode.PAPER

    def test_paper_env_explicit(self):
        with patch.dict(os.environ, _env(TRADING_MODE="paper"), clear=True):
            assert resolve_trading_mode() == TradingExecutionMode.PAPER

    def test_sandbox_env(self):
        with patch.dict(os.environ, _env(TRADING_MODE="sandbox"), clear=True):
            assert resolve_trading_mode() == TradingExecutionMode.SANDBOX

    def test_paper_mode_returns_use_sandbox_false(self):
        with patch.dict(os.environ, _env(TRADING_MODE="paper"), clear=True):
            assert get_use_sandbox() is False

    def test_sandbox_mode_returns_use_sandbox_true(self):
        with patch.dict(os.environ, _env(TRADING_MODE="sandbox"), clear=True):
            assert get_use_sandbox() is True

    def test_live_downgrade_without_confirm(self):
        """TRADING_MODE=live without LIVE_CONFIRM env is downgraded to sandbox."""
        with patch.dict(
            os.environ,
            _env(
                TRADING_MODE="live",
                CRYPTOCOM_API_KEY="k",
                CRYPTOCOM_API_SECRET="s",
                MAX_NOTIONAL_USD_PER_TRADE="50",
                # TRADING_MODE_LIVE_CONFIRM intentionally absent
            ),
            clear=True,
        ):
            result = resolve_trading_mode()
        assert result != TradingExecutionMode.LIVE

    def test_live_downgrade_without_api_keys(self):
        with patch.dict(
            os.environ,
            _env(
                TRADING_MODE="live",
                TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
                MAX_NOTIONAL_USD_PER_TRADE="50",
            ),
            clear=True,
        ):
            result = resolve_trading_mode()
        assert result != TradingExecutionMode.LIVE

    def test_live_downgrade_without_notional_cap(self):
        with patch.dict(
            os.environ,
            _env(
                TRADING_MODE="live",
                TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
                CRYPTOCOM_API_KEY="k",
                CRYPTOCOM_API_SECRET="s",
            ),
            clear=True,
        ):
            result = resolve_trading_mode()
        assert result != TradingExecutionMode.LIVE

    def test_live_downgrade_without_runtime_gate(self):
        """Even with all env gates satisfied, missing runtime gate downgrades."""
        disable_live_runtime_gate()
        with patch.dict(
            os.environ,
            _env(
                TRADING_MODE="live",
                TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
                CRYPTOCOM_API_KEY="k",
                CRYPTOCOM_API_SECRET="s",
                MAX_NOTIONAL_USD_PER_TRADE="50",
            ),
            clear=True,
        ):
            result = resolve_trading_mode()
        assert result == TradingExecutionMode.SANDBOX

    def test_live_resolves_when_all_gates_pass(self):
        """With all env gates AND runtime gate, mode resolves to LIVE."""
        enable_live_runtime_gate()
        try:
            with patch.dict(
                os.environ,
                _env(
                    TRADING_MODE="live",
                    TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
                    CRYPTOCOM_API_KEY="k",
                    CRYPTOCOM_API_SECRET="s",
                    MAX_NOTIONAL_USD_PER_TRADE="50",
                ),
                clear=True,
            ):
                result = resolve_trading_mode()
            assert result == TradingExecutionMode.LIVE
        finally:
            disable_live_runtime_gate()

    def test_unknown_trading_mode_env_defaults_paper(self):
        with patch.dict(os.environ, _env(TRADING_MODE="turbo"), clear=True):
            assert resolve_trading_mode() == TradingExecutionMode.PAPER

    def test_case_insensitive_sandbox(self):
        for variant in ("SANDBOX", "Sandbox", "sandbox"):
            with patch.dict(os.environ, _env(TRADING_MODE=variant), clear=True):
                assert resolve_trading_mode() == TradingExecutionMode.SANDBOX

    def test_case_insensitive_paper(self):
        for variant in ("PAPER", "Paper", "paper"):
            with patch.dict(os.environ, _env(TRADING_MODE=variant), clear=True):
                assert resolve_trading_mode() == TradingExecutionMode.PAPER


# ---------------------------------------------------------------------------
# assert_live_preconditions()
# ---------------------------------------------------------------------------


class TestAssertLivePreconditions:
    def test_returns_list(self):
        with patch.dict(os.environ, _CLEAN_ENV, clear=True):
            assert isinstance(assert_live_preconditions(), list)

    def test_missing_api_key_reported(self):
        with patch.dict(os.environ, _CLEAN_ENV, clear=True):
            failures = assert_live_preconditions()
        assert any("api_key" in f.lower() or "api key" in f.lower() for f in failures)

    def test_missing_api_secret_reported(self):
        with patch.dict(os.environ, _env(CRYPTOCOM_API_KEY="k"), clear=True):
            failures = assert_live_preconditions()
        assert any("secret" in f.lower() for f in failures)

    def test_missing_live_confirm_reported(self):
        with patch.dict(
            os.environ,
            _env(
                CRYPTOCOM_API_KEY="k",
                CRYPTOCOM_API_SECRET="s",
                MAX_NOTIONAL_USD_PER_TRADE="50",
            ),
            clear=True,
        ):
            failures = assert_live_preconditions()
        assert any("confirm" in f.lower() or "live_confirm" in f.lower() for f in failures)

    def test_missing_notional_cap_reported(self):
        with patch.dict(
            os.environ,
            _env(
                CRYPTOCOM_API_KEY="k",
                CRYPTOCOM_API_SECRET="s",
                TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
            ),
            clear=True,
        ):
            failures = assert_live_preconditions()
        assert any("notional" in f.lower() or "max_notional" in f.lower() for f in failures)

    def test_all_env_preconditions_met_returns_shorter_list(self):
        """With env gates satisfied, env-based failures are absent."""
        with patch.dict(
            os.environ,
            _env(
                CRYPTOCOM_API_KEY="k",
                CRYPTOCOM_API_SECRET="s",
                TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
                MAX_NOTIONAL_USD_PER_TRADE="50",
            ),
            clear=True,
        ):
            failures = assert_live_preconditions()
        api_key_failures = [f for f in failures if "api_key" in f.lower() or "api key" in f.lower()]
        assert len(api_key_failures) == 0

    def test_full_env_satisfaction_returns_empty(self):
        with patch.dict(
            os.environ,
            _env(
                CRYPTOCOM_API_KEY="k",
                CRYPTOCOM_API_SECRET="s",
                TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
                MAX_NOTIONAL_USD_PER_TRADE="50",
            ),
            clear=True,
        ):
            failures = assert_live_preconditions()
        assert failures == []


# ---------------------------------------------------------------------------
# get_trading_endpoint()
# ---------------------------------------------------------------------------


class TestGetTradingEndpoint:
    def test_paper_returns_empty_string(self):
        with patch.dict(os.environ, _env(TRADING_MODE="paper"), clear=True):
            ep = get_trading_endpoint()
        assert ep == "" or ep is None

    def test_sandbox_returns_uat_url(self):
        with patch.dict(os.environ, _env(TRADING_MODE="sandbox"), clear=True):
            ep = get_trading_endpoint()
        assert ep is not None and "uat" in ep.lower()

    def test_live_endpoint_is_not_uat(self):
        enable_live_runtime_gate()
        try:
            with patch.dict(
                os.environ,
                _env(
                    TRADING_MODE="live",
                    TRADING_MODE_LIVE_CONFIRM="YES_I_UNDERSTAND",
                    CRYPTOCOM_API_KEY="k",
                    CRYPTOCOM_API_SECRET="s",
                    MAX_NOTIONAL_USD_PER_TRADE="50",
                ),
                clear=True,
            ):
                ep = get_trading_endpoint()
            assert isinstance(ep, str) and "uat" not in ep.lower()
        finally:
            disable_live_runtime_gate()
