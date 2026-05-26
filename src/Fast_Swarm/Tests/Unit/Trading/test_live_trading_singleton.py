"""
Unit tests for live trading wiring — Tasks 1.2, 1.3, 1.4, 1.5

EDD: verifies that:
  1.2 - get_live_trading_service() reads TRADING_MODE for sandbox flag
  1.3 - live_trading_loop calls evaluate_and_execute with all required args
  1.5 - LiveStartRequest has no use_sandbox field
"""

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Task 1.2 — Singleton reads TRADING_MODE
# ---------------------------------------------------------------------------


class TestGetLiveTradingServiceSingleton:
    def setup_method(self):
        """Reset singleton before each test."""
        import Fast_Swarm.Trading.Services.agent_live_trading_service as svc_mod
        svc_mod._live_trading_service = None

    def teardown_method(self):
        """Reset singleton after each test."""
        import Fast_Swarm.Trading.Services.agent_live_trading_service as svc_mod
        svc_mod._live_trading_service = None

    def test_sandbox_mode_creates_service_with_use_sandbox_true(self):
        """TRADING_MODE=sandbox must produce use_sandbox=True on the singleton."""
        import Fast_Swarm.Trading.Services.agent_live_trading_service as svc_mod
        from Fast_Swarm.Config.trading_mode import disable_live_runtime_gate

        disable_live_runtime_gate()
        with patch.dict(
            os.environ,
            {"TRADING_MODE": "sandbox", "CRYPTOCOM_API_KEY": "k", "CRYPTOCOM_API_SECRET": "s"},
            clear=False,
        ):
            svc = svc_mod.get_live_trading_service()
        assert svc.use_sandbox is True, (
            "get_live_trading_service() must pass use_sandbox=True when TRADING_MODE=sandbox"
        )

    def test_paper_mode_creates_service_with_use_sandbox_false(self):
        import Fast_Swarm.Trading.Services.agent_live_trading_service as svc_mod
        from Fast_Swarm.Config.trading_mode import disable_live_runtime_gate

        disable_live_runtime_gate()
        with patch.dict(os.environ, {"TRADING_MODE": "paper"}, clear=False):
            svc = svc_mod.get_live_trading_service()
        assert svc.use_sandbox is False

    def test_singleton_returns_same_instance(self):
        import Fast_Swarm.Trading.Services.agent_live_trading_service as svc_mod

        with patch.dict(os.environ, {"TRADING_MODE": "sandbox"}, clear=False):
            svc_a = svc_mod.get_live_trading_service()
            svc_b = svc_mod.get_live_trading_service()
        assert svc_a is svc_b


# ---------------------------------------------------------------------------
# Task 1.3 — evaluate_and_execute receives required args
# ---------------------------------------------------------------------------


class TestEvaluateAndExecuteWiring:
    """
    Verify that live_trading_loop passes session, symbol, current_price, regime
    to evaluate_and_execute by inspecting the source code.
    """

    def test_evaluate_and_execute_call_has_session_kwarg(self):
        """Structural: live_trading_loop source must pass session= to evaluate_and_execute."""
        import inspect
        import Fast_Swarm.Main as main_mod

        source = inspect.getsource(main_mod.live_trading_loop)
        assert "session=session" in source, (
            "live_trading_loop must pass 'session=session' to evaluate_and_execute"
        )

    def test_evaluate_and_execute_call_has_symbol_kwarg(self):
        import inspect
        import Fast_Swarm.Main as main_mod

        source = inspect.getsource(main_mod.live_trading_loop)
        assert "symbol=symbol" in source, (
            "live_trading_loop must pass 'symbol=symbol' to evaluate_and_execute"
        )

    def test_evaluate_and_execute_call_has_current_price_kwarg(self):
        import inspect
        import Fast_Swarm.Main as main_mod

        source = inspect.getsource(main_mod.live_trading_loop)
        assert "current_price=current_price" in source, (
            "live_trading_loop must pass 'current_price=current_price' to evaluate_and_execute"
        )

    def test_evaluate_and_execute_call_has_regime_kwarg(self):
        import inspect
        import Fast_Swarm.Main as main_mod

        source = inspect.getsource(main_mod.live_trading_loop)
        assert "regime=regime" in source, (
            "live_trading_loop must pass 'regime=regime' to evaluate_and_execute"
        )

    def test_loop_uses_singleton_not_direct_instantiation(self):
        """live_trading_loop must use get_live_trading_service(), not AgentLiveTradingService()."""
        import inspect
        import Fast_Swarm.Main as main_mod

        source = inspect.getsource(main_mod.live_trading_loop)
        assert "get_live_trading_service()" in source, (
            "live_trading_loop must use get_live_trading_service() singleton"
        )
        assert "AgentLiveTradingService()" not in source, (
            "live_trading_loop must NOT directly instantiate AgentLiveTradingService()"
        )

    def test_loop_iterates_active_agents_values(self):
        """live_trading_loop must call .values() on get_all_active_agents() result."""
        import inspect
        import Fast_Swarm.Main as main_mod

        source = inspect.getsource(main_mod.live_trading_loop)
        assert "get_all_active_agents().values()" in source or (
            "active_live_agents.values()" in source
        ), "live_trading_loop must iterate over active_agents.values()"


# ---------------------------------------------------------------------------
# Task 1.5 — LiveStartRequest has no use_sandbox field
# ---------------------------------------------------------------------------


class TestLiveStartRequestNoSandboxField:
    def test_live_start_request_has_no_use_sandbox(self):
        from Fast_Swarm.Trading.Routers.trading_router import LiveStartRequest

        req = LiveStartRequest()
        assert not hasattr(req, "use_sandbox"), (
            "LiveStartRequest must not have 'use_sandbox' field — "
            "sandbox mode is controlled by TRADING_MODE env var, not per-request"
        )

    def test_live_start_request_has_symbols(self):
        from Fast_Swarm.Trading.Routers.trading_router import LiveStartRequest

        req = LiveStartRequest()
        assert hasattr(req, "symbols")

    def test_live_start_request_has_max_position_pct(self):
        from Fast_Swarm.Trading.Routers.trading_router import LiveStartRequest

        req = LiveStartRequest()
        assert hasattr(req, "max_position_pct")
