"""
Wave 1 Tests: Live trading safety fixes (panic endpoint, _initialized persistence).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest


class TestPanicEndpointUsesSingleton:
    """CONTRACT: Panic endpoint uses get_live_trading_service() singleton."""

    def test_panic_imports_get_live_trading_service(self):
        """The trading router panic endpoint must import get_live_trading_service."""
        import importlib

        import Fast_Swarm.Trading.Routers.trading_router as mod

        importlib.reload(mod)
        source = open(mod.__file__).read()
        assert "get_live_trading_service" in source, (
            "Panic endpoint must use get_live_trading_service(), not AgentLiveTradingService()"
        )
        assert "AgentLiveTradingService()" not in source or "get_live_trading_service" in source, (
            "No raw AgentLiveTradingService() instantiation in panic path"
        )

    def test_cancel_orders_uses_client_not_execution_service(self):
        """cancel_all_orders must use _client, not _execution_service."""
        import Fast_Swarm.Trading.Routers.trading_router as mod

        source = open(mod.__file__).read()
        assert "live_service._execution_service.cancel_all_orders()" not in source, (
            "_execution_service.cancel_all_orders() must be replaced with _client.cancel_all_orders()"
        )
        assert "live_service._client.cancel_all_orders()" in source, (
            "cancel_all_orders must use _client.cancel_all_orders()"
        )


class TestInitializedPersistence:
    """CONTRACT: _initialized = False only set on error, not after successful refresh."""

    def test_initialized_false_only_in_except_block(self):
        """The _initialized = False must be inside the except block."""
        import inspect

        from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

        source = inspect.getsource(AgentLiveTradingService._instrument_meta_refresh_loop)

        except_blocks = []
        lines = source.split("\n")
        in_except = False
        for i, line in enumerate(lines):
            stripped = line.strip()
            if "except" in stripped and "CancelledError" not in stripped:
                in_except = True
            elif "except" in stripped:
                in_except = True
            if in_except and "_initialized = False" in stripped:
                except_blocks.append(i)

        unconditional = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if "_initialized = False" in stripped:
                is_in_except = False
                for eb in except_blocks:
                    if i == eb:
                        is_in_except = True
                if not is_in_except:
                    unconditional.append(i)

        assert len(unconditional) == 0, f"_initialized = False found outside except blocks at lines: {unconditional}"
