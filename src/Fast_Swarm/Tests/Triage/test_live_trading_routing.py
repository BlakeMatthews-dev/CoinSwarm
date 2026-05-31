"""
Triage tests: live trading routing contracts.

Item 6 from docs/PROFITABILITY_SPECS.md:
  LiveExecutionService and AgentLiveTradingService exist but are not wired
  into the main execution loop. These tests pin the public interface so that
  any future wiring can be validated cheaply and regressions are caught.

Tests cover:
  - LiveExecutionService is importable and constructable
  - is_ready() correctly reflects initialization state
  - initialize() returns False without credentials (safe default)
  - get_live_execution_service() factory is importable
  - AgentLiveTradingService is importable
"""

import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch


# ---------------------------------------------------------------------------
# Import contracts
# ---------------------------------------------------------------------------

class TestLiveExecutionImports:
    """All live trading symbols are importable."""

    def test_live_execution_service_importable(self):
        from Fast_Swarm.Trading.Services.live_execution_service import LiveExecutionService
        assert LiveExecutionService is not None

    def test_get_live_execution_service_factory_importable(self):
        from Fast_Swarm.Trading.Services.live_execution_service import get_live_execution_service
        assert callable(get_live_execution_service)

    def test_agent_live_trading_service_importable(self):
        from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService
        assert AgentLiveTradingService is not None

    def test_approval_queue_service_importable(self):
        from Fast_Swarm.Trading.Services.approval_queue_service import ApprovalQueueService
        assert ApprovalQueueService is not None


# ---------------------------------------------------------------------------
# LiveExecutionService construction
# ---------------------------------------------------------------------------

class TestLiveExecutionServiceConstruction:
    """Constructor stores config without making network calls."""

    def _make_svc(self, use_sandbox=True):
        from Fast_Swarm.Trading.Services.live_execution_service import LiveExecutionService
        return LiveExecutionService(use_sandbox=use_sandbox)

    def test_construction_does_not_raise(self):
        svc = self._make_svc()
        assert svc is not None

    def test_not_initialized_at_construction(self):
        """AC-6.1: service is NOT ready before initialize() is called."""
        svc = self._make_svc()
        assert svc._initialized is False

    def test_is_ready_false_before_initialize(self):
        """is_ready() returns False before initialize()."""
        svc = self._make_svc()
        assert svc.is_ready() is False

    def test_sandbox_flag_stored(self):
        svc = self._make_svc(use_sandbox=True)
        assert svc.use_sandbox is True

    def test_no_client_at_construction(self):
        svc = self._make_svc()
        assert svc._client is None


# ---------------------------------------------------------------------------
# initialize() safe default — no credentials
# ---------------------------------------------------------------------------

class TestLiveExecutionInitializeNoCredentials:
    """initialize() returns False (safe default) when no API credentials are set."""

    @pytest.mark.asyncio
    async def test_initialize_returns_false_without_credentials(self):
        """AC-6.2: Missing credentials -> initialize() = False, no exception."""
        from Fast_Swarm.Trading.Services.live_execution_service import LiveExecutionService
        svc = LiveExecutionService(api_key="", api_secret="", use_sandbox=True)
        result = await svc.initialize()
        assert result is False

    @pytest.mark.asyncio
    async def test_is_ready_false_after_failed_initialize(self):
        from Fast_Swarm.Trading.Services.live_execution_service import LiveExecutionService
        svc = LiveExecutionService(api_key="", api_secret="", use_sandbox=True)
        await svc.initialize()
        assert svc.is_ready() is False

    @pytest.mark.asyncio
    async def test_close_is_safe_when_not_initialized(self):
        """close() on an un-initialized service must not raise."""
        from Fast_Swarm.Trading.Services.live_execution_service import LiveExecutionService
        svc = LiveExecutionService(api_key="", api_secret="", use_sandbox=True)
        await svc.close()  # Must not raise


# ---------------------------------------------------------------------------
# get_live_execution_service() singleton factory
# ---------------------------------------------------------------------------

class TestGetLiveExecutionServiceFactory:
    """Factory returns a LiveExecutionService instance."""

    def test_factory_returns_instance(self):
        from Fast_Swarm.Trading.Services.live_execution_service import (
            LiveExecutionService,
            get_live_execution_service,
        )
        svc = get_live_execution_service()
        assert isinstance(svc, LiveExecutionService)

    def test_factory_returns_sandbox_by_default(self):
        from Fast_Swarm.Trading.Services.live_execution_service import get_live_execution_service
        svc = get_live_execution_service()
        assert svc.use_sandbox is True


# ---------------------------------------------------------------------------
# AgentLiveTradingService construction
# ---------------------------------------------------------------------------

class TestAgentLiveTradingServiceConstruction:
    """AgentLiveTradingService can be constructed without network calls."""

    def test_construction_does_not_raise(self):
        from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService
        svc = AgentLiveTradingService()
        assert svc is not None

    def test_service_has_no_active_sessions_at_start(self):
        """No live trading sessions active on fresh construction."""
        from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService
        svc = AgentLiveTradingService()
        # Service must not be in a "running" state out of the box
        running = getattr(svc, "_running", False) or getattr(svc, "is_running", False)
        # Accept False bool or a callable that returns False
        if callable(running):
            running = running()
        assert not running
