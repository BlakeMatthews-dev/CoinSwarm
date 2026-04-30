"""
Tests for AgentLiveTradingService - the direct agent -> Crypto.com execution bridge.

Covers initialization, pattern evaluation, order placement, fill polling,
emergency exits, and error handling. All exchange API calls are mocked.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def service():
    """Create a service with fake credentials."""
    svc = AgentLiveTradingService(
        api_key="test-key",
        api_secret="test-secret",
        use_sandbox=True,
    )
    return svc


@pytest.fixture
def mock_client():
    """Create a fully-mocked CryptoComRESTClient."""
    client = AsyncMock()
    client.get_account_balance = AsyncMock(return_value={"USD": 10000.0})
    client.get_positions = AsyncMock(return_value=[])
    client.place_limit_order = AsyncMock(
        return_value={
            "order_id": "ord-123",
            "client_oid": "c-123",
            "symbol": "BTCUSD-PERP",
            "side": "buy",
            "size": 0.01,
            "price": 50050.0,
            "status": "submitted",
            "commission": 0,
        }
    )
    client.place_market_order = AsyncMock(
        return_value={
            "order_id": "ord-mkt-456",
            "symbol": "BTCUSD-PERP",
            "side": "sell",
            "size": 0.01,
            "price": 49900.0,
            "status": "filled",
            "commission": 0,
        }
    )
    client.get_order_status = AsyncMock(
        return_value={
            "order_id": "ord-123",
            "symbol": "BTCUSD-PERP",
            "side": "buy",
            "status": "filled",
            "size": 0.01,
            "filled_size": 0.01,
            "avg_price": 50050.0,
            "commission": 0.5,
        }
    )
    client.cancel_order = AsyncMock(return_value=True)
    client.cancel_all_orders = AsyncMock(return_value=1)
    client.close = AsyncMock()
    # EXEC-9: an empty precision cache means _cached_min_notional_usd returns
    # None and the validator falls back to its default. Explicit empty dict
    # (vs AsyncMock auto-attr) silences "coroutine never awaited" noise.
    client._instrument_meta = {}
    # EXEC-8: protective stop is placed after every entry fill. Default mock
    # returns success so existing tests don't hit the retry-then-force-close
    # fallback path (which would emit async-mock warnings under polling).
    client.place_stop_loss_order = AsyncMock(
        return_value={
            "order_id": "stop-ord-789",
            "client_oid": "c-123-stop",
            "symbol": "BTCUSD-PERP",
            "side": "sell",
            "size": 0.01,
            "trigger_price": 47547.5,
            "type": "stop_loss",
            "ref_price_type": "MARK_PRICE",
            "status": "ACTIVE",
        }
    )
    return client


@pytest.fixture
def initialized_service(service, mock_client):
    """Service with mock client already injected."""
    service._client = mock_client
    service._initialized = True
    return service


@pytest.fixture
def mock_session():
    """Create a mock AsyncSession."""
    session = AsyncMock()
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    # exec returns a mock result whose .first() returns an agent
    mock_result = MagicMock()
    mock_agent = MagicMock()
    mock_agent.agent_id = "agent-001"
    mock_agent.name = "TestAgent"
    mock_agent.status = "active"
    mock_agent.traits = {"kelly_fraction": 0.1, "risk_tolerance": 0.5}
    mock_agent.assigned_patterns = {
        "pat-1": {
            "entry_conditions": {"rsi": {"operator": "<", "value": 30}},
            "exit_conditions": {"rsi": {"operator": ">", "value": 70}},
            "direction": "long",
        }
    }
    mock_agent.pattern_weights = {"pat-1": 1.0}
    mock_result.first.return_value = mock_agent
    session.exec = AsyncMock(return_value=mock_result)
    return session


@pytest.fixture
def sample_candle_data():
    """Sample candle data with indicators."""
    return {
        "open": 50000.0,
        "high": 50500.0,
        "low": 49500.0,
        "close": 50200.0,
        "volume": 1000.0,
        "rsi": 25.0,
        "volume_ratio": 1.8,
        "defensive_trigger": 0,
    }


# =============================================================================
# Init Tests (~4 tests)
# =============================================================================


class TestInit:
    """Test service initialization."""

    @pytest.mark.asyncio
    async def test_init_with_credentials(self, service):
        """Service stores credentials from constructor."""
        assert service.api_key == "test-key"
        assert service.api_secret == "test-secret"
        assert service.use_sandbox is True

    @pytest.mark.asyncio
    async def test_init_without_credentials(self):
        """Service falls back to env vars when no creds provided."""
        with patch.dict("os.environ", {"CRYPTOCOM_API_KEY": "", "CRYPTOCOM_API_SECRET": ""}, clear=False):
            svc = AgentLiveTradingService()
            result = await svc.initialize()
            assert result is False

    @pytest.mark.asyncio
    async def test_initialize_creates_client(self):
        """Successful initialize creates exchange client."""
        svc = AgentLiveTradingService(api_key="k", api_secret="s", use_sandbox=True)
        with patch("Fast_Swarm.Trading.Services.agent_live_trading_service.create_cryptocom_client") as mock_create:
            mock_create.return_value = AsyncMock()
            result = await svc.initialize()
            assert result is True
            assert svc.is_ready() is True
            mock_create.assert_called_once_with(api_key="k", api_secret="s", use_sandbox=True)

    @pytest.mark.asyncio
    async def test_initialize_handles_exception(self):
        """Initialize returns False on client creation error."""
        svc = AgentLiveTradingService(api_key="k", api_secret="s")
        with patch(
            "Fast_Swarm.Trading.Services.agent_live_trading_service.create_cryptocom_client",
            side_effect=RuntimeError("connection refused"),
        ):
            result = await svc.initialize()
            assert result is False
            assert svc.is_ready() is False


# =============================================================================
# Evaluate Tests (~8 tests)
# =============================================================================


class TestEvaluate:
    """Test pattern evaluation and signal generation."""

    @pytest.fixture(autouse=True)
    def bypass_data1_gate(self):
        """Provide a fresh-quote stream manager so DATA-1 gates always pass.

        Tests in this class exercise post-gate logic (pause, daily limit, etc.),
        not the freshness gate itself. That gate is covered by test_data_freshness.py.
        """
        import time
        from unittest.mock import MagicMock

        mock_sm = MagicMock()
        mock_sm.get_last_quote_at.return_value = time.monotonic()
        mock_sm.get_freshness_blocked_until.return_value = 0.0
        mock_sm.get_cross_exchange_prices.return_value = {}

        with patch("Fast_Swarm.Dependencies.get_stream_manager", return_value=mock_sm):
            yield

    @pytest.mark.asyncio
    async def test_evaluate_returns_none_if_agent_not_active(
        self, initialized_service, mock_session, sample_candle_data
    ):
        """evaluate_and_execute returns None if agent is not in active_agents."""
        result = await initialized_service.evaluate_and_execute(
            mock_session, "nonexistent-agent", "BTC-USDT", 50000.0, sample_candle_data
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_evaluate_returns_none_when_paused(self, initialized_service, mock_session, sample_candle_data):
        """No action when agent is paused."""
        initialized_service.active_agents["agent-001"] = {
            "agent_id": "agent-001",
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": True,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }
        result = await initialized_service.evaluate_and_execute(
            mock_session, "agent-001", "BTC-USDT", 50000.0, sample_candle_data
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_evaluate_respects_daily_trade_limit(self, initialized_service, mock_session, sample_candle_data):
        """No action when daily trade limit reached."""
        initialized_service.active_agents["agent-001"] = {
            "agent_id": "agent-001",
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 10,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 10,
            "daily_reset": datetime.now(UTC).date(),
        }
        result = await initialized_service.evaluate_and_execute(
            mock_session, "agent-001", "BTC-USDT", 50000.0, sample_candle_data
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_evaluate_hold_signal_returns_none(self, initialized_service, mock_session):
        """Hold signal produces no action."""
        initialized_service.active_agents["agent-001"] = {
            "agent_id": "agent-001",
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }
        with patch.object(initialized_service, "_evaluate_patterns", return_value="hold"):
            result = await initialized_service.evaluate_and_execute(
                mock_session, "agent-001", "BTC-USDT", 50000.0, {"defensive_trigger": 0}
            )
            assert result is None

    @pytest.mark.asyncio
    async def test_defensive_trigger_closes_existing_position(self, initialized_service, mock_session):
        """DEFENSIVE trigger force-closes an open position via market order."""
        initialized_service.active_agents["agent-001"] = {
            "agent_id": "agent-001",
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {
                "BTC-USDT": {
                    "trade_id": "trade-abc",
                    "side": "long",
                    "size": 0.01,
                    "entry_price": 49000.0,
                    "size_usd": 490.0,
                    "entry_time": datetime.now(UTC),
                }
            },
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 1,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 1,
            "daily_reset": datetime.now(UTC).date(),
        }
        candle = {"defensive_trigger": 1}
        result = await initialized_service.evaluate_and_execute(mock_session, "agent-001", "BTC-USDT", 50000.0, candle)
        assert result is not None
        assert result.get("action") in ("emergency_closed", "emergency_close_failed")

    @pytest.mark.asyncio
    async def test_defensive_trigger_blocks_new_entry(self, initialized_service, mock_session):
        """DEFENSIVE trigger without position blocks new entries."""
        initialized_service.active_agents["agent-001"] = {
            "agent_id": "agent-001",
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }
        candle = {"defensive_trigger": 1}
        result = await initialized_service.evaluate_and_execute(mock_session, "agent-001", "BTC-USDT", 50000.0, candle)
        assert result is None

    @pytest.mark.asyncio
    async def test_evaluate_patterns_returns_hold_without_patterns(self, initialized_service):
        """Agent with no assigned patterns returns hold."""
        agent = MagicMock()
        agent.assigned_patterns = None
        result = await initialized_service._evaluate_patterns(agent, {})
        assert result == "hold"

    @pytest.mark.asyncio
    async def test_evaluate_patterns_returns_hold_with_empty_patterns(self, initialized_service):
        """Agent with empty assigned_patterns returns hold."""
        agent = MagicMock()
        agent.assigned_patterns = {}
        result = await initialized_service._evaluate_patterns(agent, {})
        assert result == "hold"


# =============================================================================
# Order Placement Tests (~8 tests)
# =============================================================================


class TestOrderPlacement:
    """Test order placement through the exchange API."""

    @pytest.fixture(autouse=True)
    def _lift_notional_cap(self, monkeypatch):
        # These tests exercise order mechanics (side, buffer, kelly sizing,
        # DB recording), NOT the notional-cap gate (covered separately in
        # TestValidateMaxNotional). kelly=0.1 * $10k = $1k, which exceeds the
        # $500 default cap. Raise the cap to $1M so RISK-1 doesn't fire here.
        import Fast_Swarm.Validation.live_trading_validator as _v

        monkeypatch.setitem(_v.validate_pre_order.__kwdefaults__, "max_notional_usd", 1_000_000.0)

    def _setup_agent(self, service, agent_id="agent-001"):
        """Helper to register an active agent."""
        service.active_agents[agent_id] = {
            "agent_id": agent_id,
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }

    @pytest.mark.asyncio
    async def test_place_entry_order_long(self, initialized_service, mock_session, mock_client):
        """Placing a long entry order calls place_limit_order with buy side."""
        self._setup_agent(initialized_service)
        mock_client.get_account_balance.return_value = {"USD": 10000.0}
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.1}
        agent.pattern_weights = {}

        result = await initialized_service._place_entry_order(
            mock_session, agent, "BTC-USDT", "long", 50000.0, {}, "bull"
        )
        assert result["action"] == "order_placed"
        assert result["side"] == "long"
        mock_client.place_limit_order.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_place_entry_order_short(self, initialized_service, mock_session, mock_client):
        """Placing a short entry order uses sell side."""
        self._setup_agent(initialized_service)
        mock_client.get_account_balance.return_value = {"USD": 10000.0}
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.1}
        agent.pattern_weights = {}

        result = await initialized_service._place_entry_order(
            mock_session, agent, "BTC-USDT", "short", 50000.0, {}, "bear"
        )
        assert result["action"] == "order_placed"
        assert result["side"] == "short"

    @pytest.mark.asyncio
    async def test_place_entry_order_applies_buffer(self, initialized_service, mock_session, mock_client):
        """Long entry price includes 0.1% buffer above signal price."""
        self._setup_agent(initialized_service)
        mock_client.get_account_balance.return_value = {"USD": 10000.0}
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.1}
        agent.pattern_weights = {}

        await initialized_service._place_entry_order(mock_session, agent, "BTC-USDT", "long", 50000.0, {}, "bull")

        call_kwargs = mock_client.place_limit_order.call_args
        limit_price = call_kwargs.kwargs.get("price") or call_kwargs[1].get("price")
        expected = 50000.0 * (1 + 0.001)
        assert abs(limit_price - expected) < 0.01

    @pytest.mark.asyncio
    async def test_place_entry_order_respects_kelly_fraction(self, initialized_service, mock_session, mock_client):
        """Position size derived from kelly_fraction of available balance."""
        self._setup_agent(initialized_service)
        mock_client.get_account_balance.return_value = {"USD": 20000.0}
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.05}
        agent.pattern_weights = {}

        result = await initialized_service._place_entry_order(
            mock_session, agent, "BTC-USDT", "long", 50000.0, {}, "bull"
        )
        # kelly=0.05 of 20k = 1000 USD / 50000 = 0.02 BTC
        assert abs(result["size_usd"] - 1000.0) < 1.0

    @pytest.mark.asyncio
    async def test_place_entry_order_caps_at_max_position_pct(self, initialized_service, mock_session, mock_client):
        """Position size capped at max_position_pct even if kelly is higher."""
        self._setup_agent(initialized_service)
        initialized_service.active_agents["agent-001"]["max_position_pct"] = 0.05
        mock_client.get_account_balance.return_value = {"USD": 10000.0}
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.5}  # 50% kelly, but capped at 5%
        agent.pattern_weights = {}

        result = await initialized_service._place_entry_order(
            mock_session, agent, "BTC-USDT", "long", 50000.0, {}, "bull"
        )
        assert result["size_usd"] <= 10000.0 * 0.05 + 1.0

    @pytest.mark.asyncio
    async def test_place_entry_order_records_to_db(self, initialized_service, mock_session, mock_client):
        """Order placement records LiveTradeUnified to the database."""
        self._setup_agent(initialized_service)
        mock_client.get_account_balance.return_value = {"USD": 10000.0}
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.1}
        agent.pattern_weights = {}

        await initialized_service._place_entry_order(mock_session, agent, "BTC-USDT", "long", 50000.0, {}, "bull")
        mock_session.add.assert_called_once()
        mock_session.commit.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_place_entry_order_handles_exchange_error(self, initialized_service, mock_session, mock_client):
        """Exchange error returns error dict without crashing."""
        self._setup_agent(initialized_service)
        mock_client.get_account_balance.return_value = {"USD": 10000.0}
        mock_client.place_limit_order.return_value = {
            "error": "10006",
            "message": "Insufficient balance",
        }
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.1}
        agent.pattern_weights = {}

        result = await initialized_service._place_entry_order(
            mock_session, agent, "BTC-USDT", "long", 50000.0, {}, "bull"
        )
        assert result["action"] == "order_failed"
        assert "error" in result

    @pytest.mark.asyncio
    async def test_place_entry_order_zero_balance(self, initialized_service, mock_session, mock_client):
        """Zero balance returns error."""
        self._setup_agent(initialized_service)
        mock_client.get_account_balance.return_value = {"USD": 0.0}
        agent = MagicMock()
        agent.agent_id = "agent-001"
        agent.traits = {"kelly_fraction": 0.1}
        agent.pattern_weights = {}

        result = await initialized_service._place_entry_order(
            mock_session, agent, "BTC-USDT", "long", 50000.0, {}, "bull"
        )
        assert "error" in result


# =============================================================================
# Fill Polling Tests (~5 tests)
# =============================================================================


class TestFillPolling:
    """Test order fill status polling."""

    def _setup_agent_with_order(self, service, agent_id="agent-001"):
        """Helper to set up an agent with a pending open order."""
        service.active_agents[agent_id] = {
            "agent_id": agent_id,
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {
                "ord-123": {
                    "order_id": "ord-123",
                    "trade_id": "trade-abc",
                    "symbol": "BTC-USDT",
                    "side": "long",
                    "signal_price": 50000.0,
                    "limit_price": 50050.0,
                    "size": 0.01,
                    "size_usd": 500.0,
                    "regime": "bull",
                    "placed_at": datetime.now(UTC),
                }
            },
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }

    @pytest.mark.asyncio
    async def test_check_fills_detects_filled_order(self, initialized_service, mock_session, mock_client):
        """Filled order is detected and processed."""
        self._setup_agent_with_order(initialized_service)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-123",
            "status": "filled",
            "avg_price": 50045.0,
            "filled_size": 0.01,
        }

        events = await initialized_service.check_order_fills(mock_session)
        assert len(events) >= 1

    @pytest.mark.asyncio
    async def test_check_fills_handles_cancelled_order(self, initialized_service, mock_session, mock_client):
        """Cancelled orders are removed from tracking."""
        self._setup_agent_with_order(initialized_service)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-123",
            "status": "cancelled",
        }

        events = await initialized_service.check_order_fills(mock_session)
        assert any(e.get("action") == "order_cancelled" for e in events)

    @pytest.mark.asyncio
    async def test_check_fills_handles_api_error(self, initialized_service, mock_session, mock_client):
        """API error on status check is handled gracefully."""
        self._setup_agent_with_order(initialized_service)
        mock_client.get_order_status.return_value = {
            "error": "timeout",
            "message": "Connection timeout",
        }

        events = await initialized_service.check_order_fills(mock_session)
        # Should not crash, may return empty events
        assert isinstance(events, list)

    @pytest.mark.asyncio
    async def test_check_fills_timeout_cancels_stale_order(self, initialized_service, mock_session, mock_client):
        """Orders older than ORDER_TIMEOUT are cancelled."""
        from datetime import timedelta

        self._setup_agent_with_order(initialized_service)
        # Make the order appear old
        agent_info = initialized_service.active_agents["agent-001"]
        agent_info["open_orders"]["ord-123"]["placed_at"] = datetime.now(UTC) - timedelta(seconds=400)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-123",
            "status": "pending",
        }

        await initialized_service.check_order_fills(mock_session)
        # Should attempt to cancel the stale order
        mock_client.cancel_order.assert_awaited()

    @pytest.mark.asyncio
    async def test_check_fills_no_agents_returns_empty(self, initialized_service, mock_session):
        """No active agents means no events."""
        events = await initialized_service.check_order_fills(mock_session)
        assert events == []


# =============================================================================
# Emergency Exit Tests (~5 tests)
# =============================================================================


class TestEmergencyExit:
    """Test emergency position closing."""

    def _setup_agent_with_position(self, service, agent_id="agent-001"):
        """Helper to create agent with open position."""
        service.active_agents[agent_id] = {
            "agent_id": agent_id,
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {
                "BTC-USDT": {
                    "trade_id": "trade-abc",
                    "side": "long",
                    "size": 0.01,
                    "entry_price": 49000.0,
                    "size_usd": 490.0,
                    "entry_time": datetime.now(UTC),
                }
            },
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 1,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 1,
            "daily_reset": datetime.now(UTC).date(),
        }

    @pytest.mark.asyncio
    async def test_emergency_close_uses_market_order(self, initialized_service, mock_session, mock_client):
        """Emergency close places a market order (not limit)."""
        self._setup_agent_with_position(initialized_service)
        result = await initialized_service._emergency_close(
            mock_session, "agent-001", "BTC-USDT", 50000.0, "defensive_regime"
        )
        mock_client.place_market_order.assert_awaited_once()
        assert result["action"] == "emergency_closed"

    @pytest.mark.asyncio
    async def test_emergency_close_calculates_pnl(self, initialized_service, mock_session, mock_client):
        """Emergency close calculates P&L correctly."""
        self._setup_agent_with_position(initialized_service)
        mock_client.place_market_order.return_value = {
            "order_id": "ord-emg",
            "price": 51000.0,
            "status": "filled",
        }
        result = await initialized_service._emergency_close(
            mock_session, "agent-001", "BTC-USDT", 51000.0, "take_profit"
        )
        # Entry at 49000, exit at 51000 for long = ~4.08% profit
        assert result["pnl_pct"] > 0

    @pytest.mark.asyncio
    async def test_emergency_close_removes_position(self, initialized_service, mock_session, mock_client):
        """After emergency close, position is removed from tracking."""
        self._setup_agent_with_position(initialized_service)
        await initialized_service._emergency_close(mock_session, "agent-001", "BTC-USDT", 50000.0, "stop_loss")
        assert "BTC-USDT" not in initialized_service.active_agents["agent-001"]["positions"]

    @pytest.mark.asyncio
    async def test_emergency_close_no_position(self, initialized_service, mock_session, mock_client):
        """Emergency close with no position returns error."""
        initialized_service.active_agents["agent-001"] = {
            "agent_id": "agent-001",
            "agent_name": "Test",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {},
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }
        result = await initialized_service._emergency_close(mock_session, "agent-001", "BTC-USDT", 50000.0, "defensive")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_emergency_close_exchange_failure(self, initialized_service, mock_session, mock_client):
        """Exchange failure on emergency close returns failure action."""
        self._setup_agent_with_position(initialized_service)
        mock_client.place_market_order.return_value = {
            "error": "exchange_down",
            "message": "Exchange maintenance",
        }
        result = await initialized_service._emergency_close(mock_session, "agent-001", "BTC-USDT", 50000.0, "defensive")
        assert result["action"] == "emergency_close_failed"


# =============================================================================
# Error Handling Tests (~5 tests)
# =============================================================================


class TestErrorHandling:
    """Test error handling and edge cases."""

    @pytest.mark.asyncio
    async def test_close_cleans_up_client(self, initialized_service, mock_client):
        """close() disposes client and resets state."""
        await initialized_service.close()
        mock_client.close.assert_awaited_once()
        assert initialized_service.is_ready() is False
        assert initialized_service._client is None

    @pytest.mark.asyncio
    async def test_is_ready_false_before_init(self, service):
        """is_ready is False before initialization."""
        assert service.is_ready() is False

    @pytest.mark.asyncio
    async def test_start_live_trading_requires_init(self, service, mock_session):
        """start_live_trading fails if service not initialized."""
        result = await service.start_live_trading(mock_session, "agent-001")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_stop_live_trading_unknown_agent(self, initialized_service):
        """Stopping a non-trading agent returns error."""
        result = await initialized_service.stop_live_trading("nonexistent")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_symbol_conversion(self, initialized_service):
        """_convert_symbol maps BTC-USDT to BTCUSD-PERP."""
        result = initialized_service._convert_symbol("BTC-USDT")
        assert result == "BTCUSD-PERP"
        result2 = initialized_service._convert_symbol("ETH-USDT")
        assert result2 == "ETHUSD-PERP"


# =============================================================================
# EXEC-2: Partial-fill honesty
# =============================================================================


class TestPartialFillHandling:
    """Position size, P&L, and exit sizing must derive from filled_size, not requested."""

    def _setup_pending_entry(self, service, *, requested_size=1.0, agent_id="agent-pf"):
        """Helper: an agent with a pending entry order at requested_size."""
        service.active_agents[agent_id] = {
            "agent_id": agent_id,
            "agent_name": "PF",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {
                "ord-pf": {
                    "order_id": "ord-pf",
                    "trade_id": "trade-pf",
                    "symbol": "BTC-USDT",
                    "side": "long",
                    "signal_price": 50000.0,
                    "limit_price": 50050.0,
                    "size": requested_size,
                    "size_usd": requested_size * 50050.0,
                    "regime": "bull",
                    "placed_at": datetime.now(UTC),
                }
            },
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }

    @pytest.mark.asyncio
    async def test_partial_fill_position_size_uses_filled_not_requested(
        self, initialized_service, mock_session, mock_client
    ):
        """Requested 1.0 BTC, exchange filled only 0.4: position.size must be 0.4."""
        self._setup_pending_entry(initialized_service, requested_size=1.0)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-pf",
            "status": "filled",
            "avg_price": 50045.0,
            "cumulative_quantity": 0.4,  # crypto.com production field
        }

        events = await initialized_service.check_order_fills(mock_session)

        position = initialized_service.active_agents["agent-pf"]["positions"]["BTC-USDT"]
        assert position["size"] == 0.4
        assert position["requested_size"] == 1.0
        # size_usd recomputed from filled quantity * actual fill price
        assert position["size_usd"] == pytest.approx(0.4 * 50045.0)
        # The event surfaces the partial-fill flag for the operator
        entry_event = next(e for e in events if e.get("action") == "entry_filled")
        assert entry_event["is_partial"] is True
        assert entry_event["size"] == 0.4

    @pytest.mark.asyncio
    async def test_full_fill_marks_position_as_open_not_partial(
        self, initialized_service, mock_session, mock_client
    ):
        """Filled == requested: position is_partial flag is False (regression guard)."""
        self._setup_pending_entry(initialized_service, requested_size=0.01)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-pf",
            "status": "filled",
            "avg_price": 50045.0,
            "cumulative_quantity": 0.01,
        }

        events = await initialized_service.check_order_fills(mock_session)

        entry_event = next(e for e in events if e.get("action") == "entry_filled")
        assert entry_event["is_partial"] is False
        position = initialized_service.active_agents["agent-pf"]["positions"]["BTC-USDT"]
        assert position["size"] == 0.01

    @pytest.mark.asyncio
    async def test_legacy_filled_size_field_still_works(
        self, initialized_service, mock_session, mock_client
    ):
        """Existing tests/mocks use filled_size key; we accept that as a fallback."""
        self._setup_pending_entry(initialized_service, requested_size=0.01)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-pf",
            "status": "filled",
            "avg_price": 50045.0,
            "filled_size": 0.01,  # legacy mock field, no cumulative_quantity
        }

        await initialized_service.check_order_fills(mock_session)

        position = initialized_service.active_agents["agent-pf"]["positions"]["BTC-USDT"]
        assert position["size"] == 0.01

    @pytest.mark.asyncio
    async def test_missing_fill_size_falls_back_to_requested(
        self, initialized_service, mock_session, mock_client
    ):
        """If status omits both fill-size keys, conservatively assume full fill."""
        self._setup_pending_entry(initialized_service, requested_size=0.05)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-pf",
            "status": "filled",
            "avg_price": 50045.0,
            # no filled_size, no cumulative_quantity
        }

        await initialized_service.check_order_fills(mock_session)

        position = initialized_service.active_agents["agent-pf"]["positions"]["BTC-USDT"]
        assert position["size"] == 0.05  # fell back to requested

    @pytest.mark.asyncio
    async def test_duplicate_fill_event_is_deduped(
        self, initialized_service, mock_session, mock_client
    ):
        """A second poll seeing the same filled state must not re-process the fill."""
        self._setup_pending_entry(initialized_service, requested_size=0.01)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-pf",
            "status": "filled",
            "avg_price": 50045.0,
            "cumulative_quantity": 0.01,
        }

        # First poll processes the fill.
        events1 = await initialized_service.check_order_fills(mock_session)
        entry_count_1 = sum(1 for e in events1 if e.get("action") == "entry_filled")
        assert entry_count_1 == 1

        # Re-add the order to open_orders to simulate a concurrent-poll race
        # where the order hadn't been removed before the second poll started.
        initialized_service.active_agents["agent-pf"]["open_orders"]["ord-pf"] = {
            "order_id": "ord-pf",
            "trade_id": "trade-pf",
            "symbol": "BTC-USDT",
            "side": "long",
            "signal_price": 50000.0,
            "limit_price": 50050.0,
            "size": 0.01,
            "size_usd": 500.5,
            "regime": "bull",
            "placed_at": datetime.now(UTC),
        }

        # Second poll sees the same fill state — must NOT emit a new entry_filled event.
        events2 = await initialized_service.check_order_fills(mock_session)
        entry_count_2 = sum(1 for e in events2 if e.get("action") == "entry_filled")
        assert entry_count_2 == 0  # deduped

    @pytest.mark.asyncio
    async def test_pnl_after_partial_fill_uses_filled_size_usd(
        self, initialized_service, mock_session, mock_client
    ):
        """A 0.4-of-1.0 fill must produce P&L based on $0.4 * fill_price * pnl_pct, not $1.0."""
        # Wire entry: 1.0 requested, 0.4 filled at $50,000
        self._setup_pending_entry(initialized_service, requested_size=1.0)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-pf",
            "status": "filled",
            "avg_price": 50000.0,
            "cumulative_quantity": 0.4,
        }
        await initialized_service.check_order_fills(mock_session)

        # Now simulate an exit fill at $52,500 (5% up).
        # P&L should be 0.4 * 50,000 * 0.05 = $1,000, NOT 1.0 * 50,000 * 0.05 = $2,500.
        agent_info = initialized_service.active_agents["agent-pf"]
        position = agent_info["positions"]["BTC-USDT"]
        agent_info["open_orders"]["ord-pf-exit"] = {
            "order_id": "ord-pf-exit",
            "trade_id": position["trade_id"],
            "symbol": "BTC-USDT",
            "side": "long",
            "signal_price": 52500.0,
            "limit_price": 52400.0,
            "size": position["size"],
            "size_usd": position["size_usd"],
            "regime": "bull",
            "placed_at": datetime.now(UTC),
            "is_exit": True,
        }
        mock_client.get_order_status.return_value = {
            "order_id": "ord-pf-exit",
            "status": "filled",
            "avg_price": 52500.0,
            "cumulative_quantity": 0.4,
        }

        events = await initialized_service.check_order_fills(mock_session)
        exit_event = next(e for e in events if e.get("action") == "exit_filled")

        # 0.4 * 50,000 = $20,000 notional held; 5% gain = $1,000
        assert exit_event["pnl_usd"] == pytest.approx(0.4 * 50_000.0 * 0.05, abs=0.01)
        # And critically: NOT $2,500 (the requested-size answer)
        assert exit_event["pnl_usd"] < 1500.0


# =============================================================================
# EXEC-8: Exchange-side protective stop-loss
# =============================================================================


class TestProtectiveStop:
    """Every entry-filled position must have a stop resting on the exchange."""

    def _setup_pending_long_entry(self, service, agent_id="agent-stop"):
        """Helper: pending long entry with client_oid available for stop derivation."""
        service.active_agents[agent_id] = {
            "agent_id": agent_id,
            "agent_name": "Stop",
            "symbols": ["BTC-USDT"],
            "positions": {},
            "open_orders": {
                "ord-stop": {
                    "order_id": "ord-stop",
                    "trade_id": "trade-stop",
                    "client_oid": "agt12345-trade01-aabbccdd1122",
                    "symbol": "BTC-USDT",
                    "side": "long",
                    "signal_price": 50000.0,
                    "limit_price": 50050.0,
                    "size": 0.01,
                    "size_usd": 500.5,
                    "regime": "bull",
                    "placed_at": datetime.now(UTC),
                }
            },
            "started_at": datetime.now(UTC),
            "trades_count": 0,
            "total_pnl": 0.0,
            "paused": False,
            "max_position_pct": 0.25,
            "max_daily_trades": 10,
            "daily_trades": 0,
            "daily_reset": datetime.now(UTC).date(),
        }

    @pytest.mark.asyncio
    async def test_long_entry_fill_places_stop_below_at_5pct(
        self, initialized_service, mock_session, mock_client
    ):
        """Long fill at $50,045 must place a stop with trigger=$47,542.75 (5% below)."""
        self._setup_pending_long_entry(initialized_service)
        mock_client.get_order_status.return_value = {
            "order_id": "ord-stop",
            "status": "filled",
            "avg_price": 50045.0,
            "cumulative_quantity": 0.01,
        }

        events = await initialized_service.check_order_fills(mock_session)

        # Stop placement was called once with the right trigger price
        mock_client.place_stop_loss_order.assert_awaited_once()
        call_kwargs = mock_client.place_stop_loss_order.await_args.kwargs
        assert call_kwargs["side"] == "sell"  # opposite of long
        assert call_kwargs["trigger_price"] == pytest.approx(50045.0 * 0.95)
        assert call_kwargs["size"] == 0.01

        # Stop client_oid is derived from entry's client_oid
        assert call_kwargs["client_oid"] == "agt12345-trade01-aabbccdd1122-stop"

        # Position carries stop tracking
        position = initialized_service.active_agents["agent-stop"]["positions"]["BTC-USDT"]
        assert position["stop_order_id"] == "stop-ord-789"
        assert position["stop_trigger_price"] == pytest.approx(50045.0 * 0.95)

        # Returned event surfaces stop info
        entry_event = next(e for e in events if e.get("action") == "entry_filled")
        assert entry_event["stop_status"] == "placed"
        assert entry_event["stop_order_id"] == "stop-ord-789"

    @pytest.mark.asyncio
    async def test_short_entry_fill_places_stop_above_at_5pct(
        self, initialized_service, mock_session, mock_client
    ):
        """Short fill at $50,045 must place a stop with trigger=$52,547.25 (5% above)."""
        self._setup_pending_long_entry(initialized_service)
        # Flip to short
        initialized_service.active_agents["agent-stop"]["open_orders"]["ord-stop"]["side"] = "short"
        mock_client.get_order_status.return_value = {
            "order_id": "ord-stop",
            "status": "filled",
            "avg_price": 50045.0,
            "cumulative_quantity": 0.01,
        }

        await initialized_service.check_order_fills(mock_session)

        call_kwargs = mock_client.place_stop_loss_order.await_args.kwargs
        assert call_kwargs["side"] == "buy"  # opposite of short
        assert call_kwargs["trigger_price"] == pytest.approx(50045.0 * 1.05)

    @pytest.mark.asyncio
    async def test_partial_fill_stop_sized_from_filled_not_requested(
        self, initialized_service, mock_session, mock_client
    ):
        """EXEC-2 + EXEC-8 integration: partial 0.4-of-1.0 fill places a 0.4-size stop, not 1.0."""
        self._setup_pending_long_entry(initialized_service)
        # Caller requested 1.0
        initialized_service.active_agents["agent-stop"]["open_orders"]["ord-stop"]["size"] = 1.0
        mock_client.get_order_status.return_value = {
            "order_id": "ord-stop",
            "status": "filled",
            "avg_price": 50045.0,
            "cumulative_quantity": 0.4,  # only 40% filled
        }

        await initialized_service.check_order_fills(mock_session)

        call_kwargs = mock_client.place_stop_loss_order.await_args.kwargs
        # Critical: stop is for 0.4 (what we hold), NOT 1.0 (what we asked for)
        assert call_kwargs["size"] == 0.4

    @pytest.mark.asyncio
    async def test_software_exit_cancels_resting_stop(
        self, initialized_service, mock_session, mock_client
    ):
        """When a software-side exit fills, the resting stop is cancelled to prevent double-close."""
        # Wire the position with a stop already attached
        agent_id = "agent-stop"
        self._setup_pending_long_entry(initialized_service, agent_id=agent_id)
        agent_info = initialized_service.active_agents[agent_id]
        agent_info["positions"]["BTC-USDT"] = {
            "trade_id": "trade-stop",
            "side": "long",
            "entry_price": 50000.0,
            "size": 0.01,
            "size_usd": 500.0,
            "requested_size": 0.01,
            "stop_order_id": "stop-ord-789",
            "stop_trigger_price": 47500.0,
            "entry_time": datetime.now(UTC),
        }
        # An exit order is in flight
        agent_info["open_orders"]["ord-exit"] = {
            "order_id": "ord-exit",
            "trade_id": "trade-stop",
            "symbol": "BTC-USDT",
            "side": "long",
            "signal_price": 52000.0,
            "limit_price": 51900.0,
            "size": 0.01,
            "size_usd": 520.0,
            "regime": "bull",
            "placed_at": datetime.now(UTC),
            "is_exit": True,
        }
        mock_client.get_order_status.return_value = {
            "order_id": "ord-exit",
            "status": "filled",
            "avg_price": 52000.0,
            "cumulative_quantity": 0.01,
        }
        mock_client.cancel_order.reset_mock()

        await initialized_service.check_order_fills(mock_session)

        # Stop was cancelled before exit fill processing
        mock_client.cancel_order.assert_any_await("stop-ord-789", "BTCUSD-PERP")

    @pytest.mark.asyncio
    async def test_agent_traits_can_override_stop_loss_pct(
        self, initialized_service, mock_session, mock_client
    ):
        """An agent with traits['stop_loss_pct']=0.02 (2%) gets a tighter stop."""
        self._setup_pending_long_entry(initialized_service)
        # Inject per-agent traits override
        initialized_service.active_agents["agent-stop"]["traits"] = {"stop_loss_pct": 0.02}
        mock_client.get_order_status.return_value = {
            "order_id": "ord-stop",
            "status": "filled",
            "avg_price": 50000.0,
            "cumulative_quantity": 0.01,
        }

        await initialized_service.check_order_fills(mock_session)

        call_kwargs = mock_client.place_stop_loss_order.await_args.kwargs
        # 2% below entry, not the 5% default
        assert call_kwargs["trigger_price"] == pytest.approx(50000.0 * 0.98)

    @pytest.mark.asyncio
    async def test_reconciliation_detects_orphaned_pending_orders(
        self, initialized_service, mock_session, mock_client
    ):
        """A pending DB trade whose client_oid isn't on the exchange is flagged."""
        from types import SimpleNamespace

        # Two pending trades — one matches an exchange order, one does not
        pending_matched = SimpleNamespace(
            trade_id="trade-A", client_oid="oid-found", stop_order_id=None, status="pending"
        )
        pending_orphan = SimpleNamespace(
            trade_id="trade-B", client_oid="oid-missing", stop_order_id=None, status="pending"
        )
        # Build session.execute mock that returns different result sets per call
        pending_result = MagicMock()
        pending_result.scalars.return_value.all.return_value = [pending_matched, pending_orphan]
        open_result = MagicMock()
        open_result.scalars.return_value.all.return_value = []

        mock_session.execute = AsyncMock(side_effect=[pending_result, open_result])
        mock_client.get_open_orders = AsyncMock(return_value=[{"client_oid": "oid-found"}])

        report = await initialized_service._reconcile_in_flight_trades(mock_session)

        assert report["pending_matched"] == ["trade-A"]
        assert report["pending_no_exchange_match"] == ["trade-B"]

    @pytest.mark.asyncio
    async def test_reconciliation_detects_open_positions_without_stop(
        self, initialized_service, mock_session, mock_client
    ):
        """An open position with no stop_order_id is flagged for stop-replacement attention."""
        from types import SimpleNamespace

        open_with_stop = SimpleNamespace(
            trade_id="trade-X",
            client_oid="oid-x",
            stop_order_id="stop-1",
            status="open",
        )
        open_naked = SimpleNamespace(
            trade_id="trade-Y",
            client_oid="oid-y",
            stop_order_id=None,
            status="open_partial",
        )
        pending_result = MagicMock()
        pending_result.scalars.return_value.all.return_value = []
        open_result = MagicMock()
        open_result.scalars.return_value.all.return_value = [open_with_stop, open_naked]

        mock_session.execute = AsyncMock(side_effect=[pending_result, open_result])
        mock_client.get_open_orders = AsyncMock(return_value=[])

        report = await initialized_service._reconcile_in_flight_trades(mock_session)

        assert report["open_positions_with_stop"] == ["trade-X"]
        assert report["open_positions_without_stop"] == ["trade-Y"]

    @pytest.mark.asyncio
    async def test_reconciliation_returns_empty_when_uninitialized(
        self, service, mock_session
    ):
        """Service without a client returns an empty report (no false alarms)."""
        # service is the un-initialized fixture — _client is None
        report = await service._reconcile_in_flight_trades(mock_session)
        assert report["pending_matched"] == []
        assert report["pending_no_exchange_match"] == []
        assert report["open_positions_with_stop"] == []
        assert report["open_positions_without_stop"] == []

    @pytest.mark.asyncio
    async def test_invalid_stop_loss_pct_falls_back_to_default(
        self, initialized_service, mock_session, mock_client
    ):
        """traits['stop_loss_pct'] = 0 or > 0.5 is invalid → silently uses 5% default."""
        self._setup_pending_long_entry(initialized_service)
        initialized_service.active_agents["agent-stop"]["traits"] = {"stop_loss_pct": 0.99}
        mock_client.get_order_status.return_value = {
            "order_id": "ord-stop",
            "status": "filled",
            "avg_price": 50000.0,
            "cumulative_quantity": 0.01,
        }

        await initialized_service.check_order_fills(mock_session)

        call_kwargs = mock_client.place_stop_loss_order.await_args.kwargs
        # Default 5%, not the invalid 99%
        assert call_kwargs["trigger_price"] == pytest.approx(50000.0 * 0.95)

    @pytest.mark.asyncio
    async def test_stop_placement_failure_triggers_force_close(
        self, initialized_service, mock_session, mock_client
    ):
        """All retries fail → emergency market close so no naked exposure remains."""
        from Fast_Swarm.exchanges.cryptocom_rest import OrderRejectedError

        self._setup_pending_long_entry(initialized_service)
        # Stop placement always rejects (e.g. trigger already breached)
        mock_client.place_stop_loss_order.side_effect = OrderRejectedError(
            code=10004,
            message="trigger price already breached",
            raw={},
        )
        mock_client.get_order_status.return_value = {
            "order_id": "ord-stop",
            "status": "filled",
            "avg_price": 50045.0,
            "cumulative_quantity": 0.01,
        }
        # Patch sleep so the test doesn't take 7 seconds (1+2+4 backoff)
        with patch("Fast_Swarm.Trading.Services.agent_live_trading_service.asyncio.sleep", new=AsyncMock()):
            events = await initialized_service.check_order_fills(mock_session)

        # All 3 retries attempted
        assert mock_client.place_stop_loss_order.await_count == 3
        # Returned event reflects the safety escalation
        entry_event = next(e for e in events if e.get("action") == "entry_filled")
        assert entry_event["stop_status"] == "force_closed"
        assert entry_event["stop_order_id"] is None
        # Emergency market close was triggered
        mock_client.place_market_order.assert_awaited()
