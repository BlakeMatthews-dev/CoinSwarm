"""
Unit tests for trading mode status and admin endpoints — Tasks 1.6 and 3.2

EDD red phase: written before implementation.
Router prefix is /trading (from APIRouter(prefix="/trading")), so endpoints
are at /trading/mode/status and /trading/admin/enable-live.
"""

import os
from unittest.mock import patch

import pytest
from httpx import ASGITransport, AsyncClient


# ---------------------------------------------------------------------------
# App fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def trading_app():
    from fastapi import FastAPI
    from Fast_Swarm.Trading.Routers.trading_router import router

    app = FastAPI()
    app.include_router(router)
    return app


# ---------------------------------------------------------------------------
# GET /trading/mode/status
# ---------------------------------------------------------------------------


class TestTradingModeStatusEndpoint:
    @pytest.mark.asyncio
    async def test_status_returns_200(self, trading_app):
        transport = ASGITransport(app=trading_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/trading/mode/status")
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_status_includes_mode_field(self, trading_app):
        transport = ASGITransport(app=trading_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/trading/mode/status")
        assert "mode" in response.json()

    @pytest.mark.asyncio
    async def test_status_includes_sandbox_active_field(self, trading_app):
        transport = ASGITransport(app=trading_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/trading/mode/status")
        data = response.json()
        assert "sandbox_active" in data

    @pytest.mark.asyncio
    async def test_status_includes_live_preconditions_ok_field(self, trading_app):
        transport = ASGITransport(app=trading_app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/trading/mode/status")
        data = response.json()
        assert "live_preconditions_ok" in data

    @pytest.mark.asyncio
    async def test_paper_mode_sandbox_active_false(self, trading_app):
        transport = ASGITransport(app=trading_app)
        with patch.dict(os.environ, {"TRADING_MODE": "paper"}, clear=False):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/trading/mode/status")
        data = response.json()
        assert data["sandbox_active"] is False

    @pytest.mark.asyncio
    async def test_sandbox_mode_sandbox_active_true(self, trading_app):
        transport = ASGITransport(app=trading_app)
        with patch.dict(os.environ, {"TRADING_MODE": "sandbox"}, clear=False):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.get("/trading/mode/status")
        data = response.json()
        assert data["sandbox_active"] is True


# ---------------------------------------------------------------------------
# POST /trading/admin/enable-live
# ---------------------------------------------------------------------------


_TEST_LIVE_GATE_TOKEN = "test-gate-token-unit"
_AUTH_HEADERS = {"Authorization": f"Bearer {_TEST_LIVE_GATE_TOKEN}"}


class TestEnableLiveEndpoint:
    def setup_method(self):
        from Fast_Swarm.Config.trading_mode import disable_live_runtime_gate
        disable_live_runtime_gate()

    def teardown_method(self):
        from Fast_Swarm.Config.trading_mode import disable_live_runtime_gate
        disable_live_runtime_gate()

    @pytest.mark.asyncio
    async def test_enable_live_returns_200(self, trading_app):
        import os
        from unittest.mock import patch

        transport = ASGITransport(app=trading_app)
        with patch.dict(os.environ, {"LIVE_GATE_TOKEN": _TEST_LIVE_GATE_TOKEN}, clear=False):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/trading/admin/enable-live", headers=_AUTH_HEADERS
                )
        assert response.status_code == 200

    @pytest.mark.asyncio
    async def test_enable_live_sets_runtime_gate(self, trading_app):
        import os
        from unittest.mock import patch

        from Fast_Swarm.Config.trading_mode import is_runtime_live_gate_enabled

        assert not is_runtime_live_gate_enabled()
        transport = ASGITransport(app=trading_app)
        with patch.dict(os.environ, {"LIVE_GATE_TOKEN": _TEST_LIVE_GATE_TOKEN}, clear=False):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                await client.post("/trading/admin/enable-live", headers=_AUTH_HEADERS)
        assert is_runtime_live_gate_enabled()

    @pytest.mark.asyncio
    async def test_enable_live_response_includes_status(self, trading_app):
        import os
        from unittest.mock import patch

        transport = ASGITransport(app=trading_app)
        with patch.dict(os.environ, {"LIVE_GATE_TOKEN": _TEST_LIVE_GATE_TOKEN}, clear=False):
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                response = await client.post(
                    "/trading/admin/enable-live", headers=_AUTH_HEADERS
                )
        data = response.json()
        assert "status" in data or "enabled" in data
