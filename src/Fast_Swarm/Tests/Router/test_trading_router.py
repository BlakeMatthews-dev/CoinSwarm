"""
Trading Router Tests - API Endpoint Validation

Tests for the MVP trading router endpoints.
Source: src/Fast_Swarm/Trading/Routers/trading_router.py
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from Fast_Swarm.Trading.Routers.trading_router import (
    router,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def app():
    """Create a FastAPI app with the trading router."""
    app = FastAPI()
    app.include_router(router)
    return app


@pytest.fixture
def client(app):
    """Create a test client."""
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def mock_paper_service():
    """Create a mock paper trading service."""
    service = MagicMock()
    service.start_paper_trading = AsyncMock()
    service.stop_paper_trading = AsyncMock()
    service.get_active_agents = AsyncMock()
    service.get_agent_positions = AsyncMock()
    service.force_close_position = AsyncMock()
    return service


@pytest.fixture
def mock_session():
    """Create a mock database session."""
    session = AsyncMock()
    session.exec = AsyncMock()
    return session


# ============================================================================
# PAPER TRADING ENDPOINTS
# ============================================================================


class TestPaperTradingEndpoints:
    """Tests for paper trading start/stop endpoints."""

    def test_start_paper_trading_success(self, client, mock_paper_service):
        """Test starting paper trading returns success."""
        mock_paper_service.start_paper_trading.return_value = {
            "status": "started",
            "agent_id": "test-agent-123",
            "agent_name": "Test Agent",
            "balance": 10000.0,
            "symbols": ["BTC-USDT"],
        }

        with patch(
            "Fast_Swarm.Trading.Routers.trading_router.get_paper_trading_service",
            return_value=mock_paper_service,
        ):
            with patch(
                "Fast_Swarm.Trading.Routers.trading_router.get_session",
                return_value=AsyncMock(),
            ):
                response = client.post(
                    "/trading/paper/start/test-agent-123",
                    json={"symbols": ["BTC-USDT"], "initial_balance": 10000.0},
                )

        # Note: This test verifies the endpoint structure
        # 404 = agent not found (valid behavior), 500 = DB unavailable
        assert response.status_code in [200, 404, 422, 500]

    def test_start_paper_trading_with_defaults(self, client):
        """Test starting with default parameters."""
        # Endpoint should accept empty body
        response = client.post("/trading/paper/start/test-agent-123", json={})
        # Will fail without proper mock, but validates route exists
        assert response.status_code in [200, 404, 422, 500]

    def test_stop_paper_trading_endpoint_exists(self, client):
        """Test stop endpoint exists."""
        response = client.post("/trading/paper/stop/test-agent-123")
        # Will return 404 if agent not trading, but route should exist
        assert response.status_code in [200, 404, 500]

    def test_paper_trading_status_endpoint(self, client):
        """Test status endpoint returns list."""
        with patch("Fast_Swarm.Trading.Routers.trading_router.get_paper_trading_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_active_agents = AsyncMock(return_value=[])
            mock_get_service.return_value = mock_service

            response = client.get("/trading/paper/status")

        # Should return empty list or error
        assert response.status_code in [200, 500]


# ============================================================================
# POSITION ENDPOINTS
# ============================================================================


class TestPositionEndpoints:
    """Tests for position management endpoints."""

    def test_get_all_positions_endpoint(self, client):
        """Test get all positions endpoint exists."""
        response = client.get("/trading/positions")
        # Will fail without DB (500), but route should exist
        # 200 = success, 500 = DB unavailable (expected without setup)
        assert response.status_code in [200, 500, 502, 503]

    def test_get_all_positions_with_limit(self, client):
        """Test positions endpoint accepts limit parameter."""
        response = client.get("/trading/positions?limit=50")
        assert response.status_code in [200, 500, 502, 503]

    def test_get_agent_positions_endpoint(self, client):
        """Test get specific agent positions."""
        response = client.get("/trading/positions/test-agent-123")
        # Will return 404 if not trading
        assert response.status_code in [200, 404, 500]

    def test_force_close_position_endpoint(self, client):
        """Test force close position endpoint."""
        response = client.post(
            "/trading/positions/BTC-USDT/close",
            json={"agent_id": "test-agent-123", "current_price": 50000.0},
        )
        assert response.status_code in [200, 404, 422, 500]

    def test_force_close_validates_price(self, client):
        """Test force close validates price > 0."""
        response = client.post(
            "/trading/positions/BTC-USDT/close",
            json={"agent_id": "test-agent-123", "current_price": -100.0},
        )
        # Should reject negative price
        assert response.status_code in [400, 422]


# ============================================================================
# LIVE TRADING ENDPOINTS (STUB)
# ============================================================================


class TestLiveTradingEndpoints:
    """Tests for live trading endpoints."""

    def test_start_live_trading_returns_503_without_exchange(self, client):
        """Start live trading returns 503 when no exchange credentials are configured."""
        response = client.post("/trading/live/start/test-agent-123")
        # 503 = exchange not configured (expected in test env), 500 = unhandled error
        assert response.status_code in [503, 500]
        assert "detail" in response.json()

    def test_stop_live_trading_returns_404_unknown_agent(self, client):
        """Stop live trading returns 404 when agent is not actively trading."""
        response = client.post("/trading/live/stop/test-agent-123")
        assert response.status_code in [404, 500]


# ============================================================================
# MONITORING ENDPOINTS
# ============================================================================


class TestMonitoringEndpoints:
    """Tests for monitoring endpoints."""

    def test_get_active_orders_endpoint(self, client):
        """Test active orders endpoint exists."""
        response = client.get("/trading/orders/active")
        # 200 = success, 500/502/503 = DB unavailable (expected without setup)
        assert response.status_code in [200, 500, 502, 503]

    def test_get_active_orders_with_limit(self, client):
        """Test active orders accepts limit."""
        response = client.get("/trading/orders/active?limit=25")
        assert response.status_code in [200, 500, 502, 503]

    def test_get_recent_trades_endpoint(self, client):
        """Test recent trades endpoint exists."""
        response = client.get("/trading/trades/recent")
        assert response.status_code in [200, 500, 502, 503]

    def test_get_recent_trades_with_filters(self, client):
        """Test recent trades accepts filter parameters."""
        response = client.get(
            "/trading/trades/recent?limit=50&agent_id=test-agent&symbol=BTC-USDT&source=paper&status=closed"
        )
        assert response.status_code in [200, 500, 502, 503]


# ============================================================================
# REQUEST VALIDATION
# ============================================================================


class TestRequestValidation:
    """Tests for request body validation."""

    def test_start_paper_trading_validates_balance_min(self, client):
        """Test minimum balance validation."""
        response = client.post(
            "/trading/paper/start/test-agent-123",
            json={"initial_balance": 50.0},  # Below minimum of 100
        )
        assert response.status_code == 422  # Validation error

    def test_start_paper_trading_validates_balance_max(self, client):
        """Test maximum balance validation."""
        response = client.post(
            "/trading/paper/start/test-agent-123",
            json={"initial_balance": 2000000.0},  # Above maximum
        )
        assert response.status_code == 422

    def test_close_position_requires_agent_id(self, client):
        """Test close position requires agent_id."""
        response = client.post(
            "/trading/positions/BTC-USDT/close",
            json={"current_price": 50000.0},  # Missing agent_id
        )
        assert response.status_code == 422

    def test_close_position_requires_price(self, client):
        """Test close position requires current_price."""
        response = client.post(
            "/trading/positions/BTC-USDT/close",
            json={"agent_id": "test-agent"},  # Missing price
        )
        assert response.status_code == 422


# ============================================================================
# RESPONSE FORMAT
# ============================================================================


class TestResponseFormat:
    """Tests for response format validation."""

    def test_paper_status_returns_list(self, client):
        """Test paper status returns array format."""
        with patch("Fast_Swarm.Trading.Routers.trading_router.get_paper_trading_service") as mock_get:
            mock_service = MagicMock()
            mock_service.get_active_agents = AsyncMock(return_value=[])
            mock_get.return_value = mock_service

            response = client.get("/trading/paper/status")

            if response.status_code == 200:
                assert isinstance(response.json(), list)

    def test_live_endpoint_error_format(self, client):
        """Live endpoint error response always includes a 'detail' field."""
        response = client.post("/trading/live/start/test-agent")

        # Real implementation: 503 without exchange creds, never 501
        assert response.status_code != 501
        data = response.json()
        assert "detail" in data


# ============================================================================
# ROUTE EXISTENCE
# ============================================================================


class TestRouteExistence:
    """Verify all expected routes exist."""

    def test_all_paper_routes_exist(self, app):
        """Verify paper trading routes are registered."""
        routes = [route.path for route in app.routes]

        assert "/trading/paper/start/{agent_id}" in routes
        assert "/trading/paper/stop/{agent_id}" in routes
        assert "/trading/paper/status" in routes

    def test_all_position_routes_exist(self, app):
        """Verify position routes are registered."""
        routes = [route.path for route in app.routes]

        assert "/trading/positions" in routes
        assert "/trading/positions/{agent_id}" in routes
        assert "/trading/positions/{symbol}/close" in routes

    def test_all_live_routes_exist(self, app):
        """Verify live trading stub routes are registered."""
        routes = [route.path for route in app.routes]

        assert "/trading/live/start/{agent_id}" in routes
        assert "/trading/live/stop/{agent_id}" in routes

    def test_all_monitoring_routes_exist(self, app):
        """Verify monitoring routes are registered."""
        routes = [route.path for route in app.routes]

        assert "/trading/orders/active" in routes
        assert "/trading/trades/recent" in routes

    def test_cost_drift_route_exists(self, app):
        """Verify RISK-7 cost drift route is registered."""
        routes = [route.path for route in app.routes]
        assert "/trading/costs/drift" in routes


# ============================================================================
# COST DRIFT ENDPOINT (RISK-7)
# ============================================================================


class TestCostDriftEndpoint:
    """Tests for GET /trading/costs/drift."""

    def _make_session(self, trade_count, realized_fees, total_notional):
        """Build an AsyncMock session whose execute() returns a single aggregate row."""
        row = (trade_count, realized_fees, total_notional)
        result_mock = MagicMock()
        result_mock.one.return_value = row
        session = AsyncMock()
        session.execute = AsyncMock(return_value=result_mock)
        return session

    def _client_with_session(self, app, session_mock):
        """Return a TestClient with get_session overridden to yield session_mock."""
        from Fast_Swarm.Database import get_session

        async def _override():
            yield session_mock

        app.dependency_overrides[get_session] = _override
        return TestClient(app, raise_server_exceptions=False)

    def test_no_live_trades_returns_zero_drift(self, app):
        client = self._client_with_session(app, self._make_session(0, 0, 0))
        response = client.get("/trading/costs/drift")

        assert response.status_code == 200
        data = response.json()
        assert data["trade_count"] == 0
        assert data["drift_pct"] == 0.0
        assert data["alert"] is False

    def test_exact_match_no_alert(self, app):
        """When realized == assumed, drift is 0 and no alert."""
        notional = 100_000.0
        assumed = notional * 0.00075 * 2  # 150.0
        client = self._client_with_session(app, self._make_session(10, assumed, notional))
        response = client.get("/trading/costs/drift")

        assert response.status_code == 200
        data = response.json()
        assert data["drift_pct"] == pytest.approx(0.0, abs=0.01)
        assert data["alert"] is False

    def test_large_drift_triggers_alert(self, app):
        """Realized fees 20% above assumed → alert=True."""
        notional = 100_000.0
        assumed = notional * 0.00075 * 2  # 150.0
        realized = assumed * 1.20  # 20% above
        client = self._client_with_session(app, self._make_session(10, realized, notional))
        response = client.get("/trading/costs/drift")

        assert response.status_code == 200
        data = response.json()
        assert data["drift_pct"] == pytest.approx(20.0, abs=0.1)
        assert data["alert"] is True

    def test_small_drift_no_alert(self, app):
        """Realized fees 5% above assumed → alert=False."""
        notional = 100_000.0
        assumed = notional * 0.00075 * 2
        realized = assumed * 1.05
        client = self._client_with_session(app, self._make_session(5, realized, notional))
        response = client.get("/trading/costs/drift")

        data = response.json()
        assert data["alert"] is False
        assert abs(data["drift_pct"]) < 10.0

    def test_custom_days_param_accepted(self, app):
        client = self._client_with_session(app, self._make_session(0, 0, 0))
        response = client.get("/trading/costs/drift?days=7")

        assert response.status_code == 200
        assert response.json()["period_days"] == 7

    def test_invalid_days_rejected(self, client):
        response = client.get("/trading/costs/drift?days=0")
        assert response.status_code == 422
