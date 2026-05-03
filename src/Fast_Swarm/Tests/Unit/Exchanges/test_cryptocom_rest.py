"""
Tests for CryptoComRESTClient - native Crypto.com exchange REST API client.

Covers signature generation, all API methods, error handling,
and factory routing.
"""

import hashlib
import hmac
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.exchanges.cryptocom_rest import (
    CryptoComRESTClient,
    InstrumentMeta,
    OrderRejectedError,
    create_cryptocom_client,
)

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def client():
    """Create a CryptoComRESTClient with test credentials."""
    return CryptoComRESTClient(
        api_key="test-api-key",
        api_secret="test-api-secret",
        use_sandbox=True,
        timeout=5.0,
    )


@pytest.fixture
def prod_client():
    """Create a production (non-sandbox) client."""
    return CryptoComRESTClient(
        api_key="prod-key",
        api_secret="prod-secret",
        use_sandbox=False,
    )


def _seed_instrument_meta(client: CryptoComRESTClient) -> None:
    """
    Populate the precision cache so place_*_order can run.

    Mirrors what load_instrument_meta() would do at startup. Includes
    BTCUSD-PERP (4 qty decimals, 1 price decimal) and ETHUSD-PERP (3, 2)
    so a single fixture covers the symbols touched by the existing tests.
    """
    client._instrument_meta = {
        "BTCUSD-PERP": InstrumentMeta(
            symbol="BTCUSD-PERP",
            quantity_decimals=4,
            price_decimals=1,
            min_quantity=Decimal("0.0001"),
            min_notional_usd=Decimal("10"),
        ),
        "ETHUSD-PERP": InstrumentMeta(
            symbol="ETHUSD-PERP",
            quantity_decimals=3,
            price_decimals=2,
            min_quantity=Decimal("0.001"),
            min_notional_usd=Decimal("10"),
        ),
    }
    client._instrument_meta_ready.set()


@pytest.fixture
def seeded_client(client):
    """Sandbox client with the instrument-precision cache pre-populated."""
    _seed_instrument_meta(client)
    return client


# =============================================================================
# Initialization Tests (~3 tests)
# =============================================================================


class TestInit:
    """Test client initialization."""

    def test_sandbox_url(self, client):
        """Sandbox client uses UAT base URL."""
        assert "uat-api" in client.base_url

    def test_production_url(self, prod_client):
        """Production client uses api.crypto.com."""
        assert "api.crypto.com" in prod_client.base_url

    def test_initial_request_id(self, client):
        """Request ID starts at 1."""
        assert client._request_id == 1


# =============================================================================
# Signature Generation Tests (~4 tests)
# =============================================================================


class TestSignature:
    """Test HMAC-SHA256 signature generation."""

    def test_signature_produces_hex_string(self, client):
        """Signature is a valid hex string."""
        sig = client._generate_signature("private/get-account-summary", {}, 1234567890)
        assert isinstance(sig, str)
        assert len(sig) == 64  # SHA256 hex digest

    def test_signature_changes_with_params(self, client):
        """Different params produce different signatures."""
        sig1 = client._generate_signature("private/create-order", {"side": "BUY"}, 1000)
        sig2 = client._generate_signature("private/create-order", {"side": "SELL"}, 1000)
        assert sig1 != sig2

    def test_signature_changes_with_nonce(self, client):
        """Different nonces produce different signatures."""
        sig1 = client._generate_signature("private/create-order", {}, 1000)
        sig2 = client._generate_signature("private/create-order", {}, 2000)
        assert sig1 != sig2

    def test_signature_matches_manual_computation(self, client):
        """Signature matches manual HMAC-SHA256 computation."""
        method = "private/test"
        params = {"a": "1", "b": "2"}
        nonce = 9999

        # Manual computation matching the client's algorithm
        param_string = "a1b2"  # sorted keys
        sig_payload = f"{method}{client._request_id}{client.api_key}{param_string}{nonce}"
        expected = hmac.new(
            client.api_secret.encode("utf-8"),
            sig_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        result = client._generate_signature(method, params, nonce)
        assert result == expected


# =============================================================================
# Account Method Tests (~3 tests)
# =============================================================================


class TestAccountMethods:
    """Test account balance and position queries."""

    @pytest.mark.asyncio
    async def test_get_account_balance_success(self, client):
        """Successful balance query returns asset balances."""
        mock_response = {
            "position_balances": [
                {"instrument_name": "BTC", "quantity": "0.5"},
                {"instrument_name": "ETH", "quantity": "10.0"},
            ],
            "total_available_balance": "50000.0",
        }
        client._signed_request = AsyncMock(return_value=mock_response)

        balances = await client.get_account_balance()
        assert balances["BTC"] == 0.5
        assert balances["ETH"] == 10.0
        assert balances["USD"] == 50000.0

    @pytest.mark.asyncio
    async def test_get_account_balance_error(self, client):
        """Balance query error returns empty dict."""
        client._signed_request = AsyncMock(return_value={"error": "unauthorized"})
        balances = await client.get_account_balance()
        assert balances == {}

    @pytest.mark.asyncio
    async def test_get_positions_success(self, client):
        """Successful position query returns formatted positions."""
        mock_response = {
            "data": [
                {
                    "instrument_name": "BTCUSD-PERP",
                    "quantity": "0.5",
                    "avg_price": "50000",
                    "open_position_pnl": "500",
                    "cost": "25000",
                },
                {
                    "instrument_name": "ETHUSD-PERP",
                    "quantity": "-1.0",
                    "avg_price": "3000",
                    "open_position_pnl": "-50",
                    "cost": "3000",
                },
            ]
        }
        client._signed_request = AsyncMock(return_value=mock_response)

        positions = await client.get_positions()
        assert len(positions) == 2
        assert positions[0]["symbol"] == "BTCUSD-PERP"
        assert positions[0]["side"] == "long"
        assert positions[0]["size"] == 0.5
        assert positions[1]["side"] == "short"
        assert positions[1]["size"] == 1.0


# =============================================================================
# Order Method Tests (~5 tests)
# =============================================================================


class TestOrderMethods:
    """Test order placement, cancellation, and status."""

    @pytest.mark.asyncio
    async def test_place_market_order(self, seeded_client):
        """Market order sends correct params."""
        seeded_client._signed_request = AsyncMock(
            return_value={
                "order_id": "o1",
                "avg_price": "50010",
                "status": "FILLED",
            }
        )

        result = await seeded_client.place_market_order("BTCUSD-PERP", "buy", 0.1, "oid-mkt-1")
        assert result["order_id"] == "o1"
        assert result["status"] == "FILLED"

        call_args = seeded_client._signed_request.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args.kwargs.get("params", {})
        assert params["type"] == "MARKET"
        assert params["side"] == "BUY"

    @pytest.mark.asyncio
    async def test_place_limit_order(self, seeded_client):
        """Limit order sends correct params including TIF."""
        seeded_client._signed_request = AsyncMock(
            return_value={
                "order_id": "o2",
                "status": "ACTIVE",
            }
        )

        result = await seeded_client.place_limit_order(
            "BTCUSD-PERP", "sell", 0.1, 51000.0, "oid-lim-1", "IOC"
        )
        assert result["order_id"] == "o2"
        assert result["price"] == 51000.0

        call_args = seeded_client._signed_request.call_args
        params = call_args[0][1] if len(call_args[0]) > 1 else call_args.kwargs.get("params", {})
        assert params["type"] == "LIMIT"
        assert params["time_in_force"] == "IMMEDIATE_OR_CANCEL"

    @pytest.mark.asyncio
    async def test_cancel_order_success(self, client):
        """Cancel order returns True on success."""
        client._signed_request = AsyncMock(return_value={})
        result = await client.cancel_order("o1", "BTCUSD-PERP")
        assert result is True

    @pytest.mark.asyncio
    async def test_cancel_order_failure(self, client):
        """Cancel order returns False on error."""
        client._signed_request = AsyncMock(
            return_value={
                "error": "order_not_found",
                "message": "Order not found",
            }
        )
        result = await client.cancel_order("bad-id", "BTCUSD-PERP")
        assert result is False

    @pytest.mark.asyncio
    async def test_get_order_status(self, client):
        """Order status maps crypto.com status to common format."""
        client._signed_request = AsyncMock(
            return_value={
                "order_info": {
                    "order_id": "o1",
                    "instrument_name": "BTCUSD-PERP",
                    "side": "BUY",
                    "type": "LIMIT",
                    "quantity": "0.1",
                    "price": "50000",
                    "cumulative_quantity": "0.05",
                    "avg_price": "50010",
                    "status": "ACTIVE",
                    "cumulative_fee": "0.25",
                }
            }
        )

        status = await client.get_order_status("o1", "BTCUSD-PERP")
        assert status["status"] == "open"
        assert status["filled_size"] == 0.05
        assert status["commission"] == 0.25


# =============================================================================
# Ticker & Public Methods (~2 tests)
# =============================================================================


class TestPublicMethods:
    """Test public API methods."""

    @pytest.mark.asyncio
    async def test_get_ticker(self, client):
        """Ticker returns price data."""
        client._public_request = AsyncMock(
            return_value={
                "data": {
                    "a": "50000",
                    "b": "49999",
                    "k": "50001",
                    "v": "1000",
                    "h": "51000",
                    "l": "49000",
                }
            }
        )

        ticker = await client.get_ticker("BTCUSD-PERP")
        assert ticker["price"] == 50000.0
        assert ticker["bid"] == 49999.0
        assert ticker["ask"] == 50001.0
        assert ticker["volume_24h"] == 1000.0

    @pytest.mark.asyncio
    async def test_get_ticker_error(self, client):
        """Ticker error returns zero values."""
        client._public_request = AsyncMock(return_value={"error": "timeout"})
        ticker = await client.get_ticker("BTCUSD-PERP")
        assert ticker["price"] == 0
        assert ticker["bid"] == 0


# =============================================================================
# Error Handling Tests (~4 tests)
# =============================================================================


class TestErrorHandling:
    """Test error handling for various HTTP and API errors."""

    @pytest.mark.asyncio
    async def test_api_level_error(self, client):
        """Non-zero API code returns error dict."""

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "code": 10006,
            "message": "INSUFFICIENT_BALANCE",
        }
        mock_response.raise_for_status = MagicMock()

        client._client = AsyncMock()
        client._client.post = AsyncMock(return_value=mock_response)

        result = await client._signed_request("private/create-order", {"side": "BUY"})
        assert "error" in result
        assert result["message"] == "INSUFFICIENT_BALANCE"

    @pytest.mark.asyncio
    async def test_http_error(self, client):
        """HTTP status error returns error dict."""
        import httpx

        client._client = AsyncMock()
        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.raise_for_status.side_effect = httpx.HTTPStatusError(
            "Rate limited", request=MagicMock(), response=mock_response
        )
        client._client.post = AsyncMock(return_value=mock_response)

        result = await client._signed_request("private/create-order")
        assert "error" in result
        assert result["error"] == "http_error"

    @pytest.mark.asyncio
    async def test_connection_error(self, client):
        """Connection error returns error dict."""
        client._client = AsyncMock()
        client._client.post = AsyncMock(side_effect=ConnectionError("DNS failed"))

        result = await client._signed_request("private/get-account-summary")
        assert "error" in result
        assert result["error"] == "request_error"

    @pytest.mark.asyncio
    async def test_close_client(self, client):
        """close() calls aclose on underlying httpx client."""
        client._client = AsyncMock()
        await client.close()
        client._client.aclose.assert_awaited_once()


# =============================================================================
# OrderRejectedError + permanent-rejection mapping (EXEC-10)
# =============================================================================


class TestOrderRejectedError:
    """EXEC-10 spec, Feature: Typed exchange rejection errors."""

    def test_construction_carries_code_message_raw(self):
        """Scenario: A new OrderRejectedError exception type exists (fields part)."""
        raw = {"error": "10001", "message": "Invalid quantity"}
        err = OrderRejectedError(code=10001, message="Invalid quantity", raw=raw)
        assert err.code == 10001
        assert err.message == "Invalid quantity"
        assert err.raw == raw

    def test_str_includes_code_and_message(self):
        """Scenario: A new OrderRejectedError exception type exists (str repr part)."""
        err = OrderRejectedError(code=10005, message="bad balance", raw={})
        s = str(err)
        assert "10005" in s
        assert "bad balance" in s

    def test_is_exception_subclass(self):
        """Scenario: A new OrderRejectedError exception type exists (subclass part)."""
        assert issubclass(OrderRejectedError, Exception)


class TestPermanentRejectionMapping:
    """EXEC-10 spec, Feature: Typed exchange rejection errors (retry-layer mapping)."""

    @pytest.fixture(autouse=True)
    def _no_real_sleep(self, monkeypatch):
        # Speed up retry tests by stubbing asyncio.sleep used inside the retry loop.
        async def fast_sleep(*_args, **_kwargs):
            return None

        monkeypatch.setattr(
            "Fast_Swarm.exchanges.cryptocom_rest.asyncio.sleep", fast_sleep
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "code,msg",
        [
            (10001, "INVALID_QUANTITY"),
            (10002, "MIN_NOTIONAL_NOT_MET"),
            (10003, "INVALID_PRICE"),
            (10005, "INSUFFICIENT_BALANCE"),
            (10006, "ACCOUNT_SUSPENDED"),
            (10007, "INSTRUMENT_SUSPENDED"),
        ],
    )
    async def test_known_permanent_codes_raise(self, client, code, msg):
        """Scenario Outline: Enumerated permanent codes raise OrderRejectedError."""
        client._signed_request = AsyncMock(
            return_value={"error": str(code), "message": msg}
        )
        with pytest.raises(OrderRejectedError) as exc_info:
            await client._signed_request_with_retry("private/create-order", {})
        assert exc_info.value.code == code
        assert msg in exc_info.value.message
        assert exc_info.value.raw == {"error": str(code), "message": msg}

    @pytest.mark.asyncio
    async def test_unknown_numeric_code_treated_as_permanent(self, client):
        """Scenario: Unknown numeric codes are treated as permanent."""
        client._signed_request = AsyncMock(
            return_value={"error": "10099", "message": "Some new error"}
        )
        with pytest.raises(OrderRejectedError) as exc_info:
            await client._signed_request_with_retry(
                "private/create-order", {}, max_retries=3
            )
        assert exc_info.value.code == 10099
        assert client._signed_request.await_count == 1

    @pytest.mark.asyncio
    async def test_permanent_rejection_does_not_retry(self, client):
        """Scenario: Permanent rejection does not trigger retries."""
        client._signed_request = AsyncMock(
            return_value={"error": "10001", "message": "bad"}
        )
        with pytest.raises(OrderRejectedError):
            await client._signed_request_with_retry(
                "private/create-order", {}, max_retries=5
            )
        assert client._signed_request.await_count == 1

    @pytest.mark.asyncio
    async def test_transient_codes_still_retry_unchanged(self, client):
        """Scenario: Transient classifier _TRANSIENT_ERRORS is unchanged."""
        client._signed_request = AsyncMock(
            return_value={"error": "http_error", "message": "boom"}
        )
        result = await client._signed_request_with_retry(
            "private/create-order", {}, max_retries=3
        )
        assert "error" in result
        assert result["error"] == "http_error"
        assert client._signed_request.await_count == 3

    @pytest.mark.asyncio
    async def test_non_numeric_non_transient_returns_dict(self, client):
        """Scenario: Non-numeric, non-transient errors fall through to dict-return."""
        client._signed_request = AsyncMock(
            return_value={"error": "weird_string", "message": "?"}
        )
        result = await client._signed_request_with_retry(
            "private/create-order", {}, max_retries=2
        )
        assert "error" in result
        assert result["error"] == "weird_string"
        # Non-transient string => no retry
        assert client._signed_request.await_count == 1

    @pytest.mark.asyncio
    async def test_missing_error_field_returns_result(self, client):
        """Scenario: Successful responses are returned unchanged."""
        client._signed_request = AsyncMock(
            return_value={"order_id": "o1", "status": "FILLED"}
        )
        result = await client._signed_request_with_retry("private/create-order", {})
        assert result["order_id"] == "o1"


# =============================================================================
# Additional Trading Methods (~2 tests)
# =============================================================================


class TestAdditionalMethods:
    """Test open orders, cancel all, close position."""

    @pytest.mark.asyncio
    async def test_get_open_orders(self, client):
        """Open orders returns list of order dicts."""
        client._signed_request = AsyncMock(
            return_value={
                "data": [
                    {
                        "order_id": "o1",
                        "instrument_name": "BTCUSD-PERP",
                        "side": "BUY",
                        "type": "LIMIT",
                        "quantity": "0.1",
                        "price": "49000",
                        "cumulative_quantity": "0",
                        "status": "ACTIVE",
                    }
                ]
            }
        )
        orders = await client.get_open_orders("BTCUSD-PERP")
        assert len(orders) == 1
        assert orders[0]["side"] == "buy"

    @pytest.mark.asyncio
    async def test_cancel_all_orders(self, client):
        """cancel_all_orders returns count."""
        client._signed_request = AsyncMock(return_value={"count": 3})
        count = await client.cancel_all_orders("BTCUSD-PERP")
        assert count == 3


# =============================================================================
# Factory Tests (~2 tests)
# =============================================================================


class TestFactory:
    """Test create_cryptocom_client factory."""

    def test_native_client_created_by_default(self):
        """Default backend creates native CryptoComRESTClient."""
        with patch.dict("os.environ", {"EXCHANGE_BACKEND": "native"}, clear=False):
            client = create_cryptocom_client(api_key="k", api_secret="s")
            assert isinstance(client, CryptoComRESTClient)

    @pytest.mark.skipif(
        __import__("importlib.util", fromlist=["find_spec"]).find_spec("ccxt") is None,
        reason="ccxt not installed (Docker-only dependency)",
    )
    def test_ccxt_backend_creates_ccxt_client(self):
        """EXCHANGE_BACKEND=ccxt creates CCXTClient."""
        import Fast_Swarm.exchanges.ccxt_client  # ensure module is loaded for patching

        with patch.dict("os.environ", {"EXCHANGE_BACKEND": "ccxt"}, clear=False):
            with patch("Fast_Swarm.exchanges.ccxt_client.create_exchange_client") as mock_ccxt:
                mock_ccxt.return_value = MagicMock()
                create_cryptocom_client(api_key="k", api_secret="s")
                mock_ccxt.assert_called_once()

    def test_status(self, client):
        """get_status returns client info."""
        status = client.get_status()
        assert "base_url" in status
        assert "request_id" in status
        assert "timeout" in status


# =============================================================================
# EXEC-9: Instrument metadata cache + load_instrument_meta
# =============================================================================


class TestLoadInstrumentMeta:
    """load_instrument_meta() populates the per-symbol precision cache."""

    @pytest.mark.asyncio
    async def test_populates_cache_from_get_instruments(self, client):
        """Successful fetch parses symbols, decimals, mins into InstrumentMeta."""
        client.get_instruments = AsyncMock(
            return_value=[
                {
                    "symbol": "BTCUSD-PERP",
                    "quantity_decimals": 4,
                    "price_decimals": 1,
                    "min_quantity": "0.0001",
                    "min_notional": "0.5",
                },
                {
                    "symbol": "ETHUSD-PERP",
                    "quantity_decimals": 3,
                    "price_decimals": 2,
                    "min_quantity": "0.001",
                    "min_notional": "1.0",
                },
            ]
        )

        count = await client.load_instrument_meta()

        assert count == 2
        assert client._instrument_meta_ready.is_set()
        btc = client._instrument_meta["BTCUSD-PERP"]
        assert btc.quantity_decimals == 4
        assert btc.price_decimals == 1
        assert btc.min_quantity == Decimal("0.0001")
        assert btc.min_notional_usd == Decimal("0.5")

    @pytest.mark.asyncio
    async def test_zero_min_notional_falls_back_to_default(self, client):
        """Per spec: when exchange returns 0/null, the $10 fallback floor kicks in."""
        client.get_instruments = AsyncMock(
            return_value=[
                {
                    "symbol": "WEIRDCOIN-PERP",
                    "quantity_decimals": 2,
                    "price_decimals": 4,
                    "min_quantity": "1",
                    "min_notional": "0",
                },
            ]
        )

        await client.load_instrument_meta()

        assert client._instrument_meta["WEIRDCOIN-PERP"].min_notional_usd == Decimal("10.0")

    @pytest.mark.asyncio
    async def test_empty_response_keeps_prior_cache(self, client):
        """Transient empty fetch must not wipe a previously-loaded cache."""
        # Seed first
        client._instrument_meta = {"BTCUSD-PERP": MagicMock()}
        client._instrument_meta_ready.set()
        prior_size = len(client._instrument_meta)

        client.get_instruments = AsyncMock(return_value=[])

        count = await client.load_instrument_meta()

        assert count == prior_size
        assert "BTCUSD-PERP" in client._instrument_meta

    @pytest.mark.asyncio
    async def test_malformed_instrument_is_skipped_others_kept(self, client):
        """One garbage row does not poison the whole cache."""
        client.get_instruments = AsyncMock(
            return_value=[
                {"symbol": "GOOD-PERP", "quantity_decimals": 2, "price_decimals": 2,
                 "min_quantity": "1", "min_notional": "5"},
                {"symbol": "BAD-PERP", "quantity_decimals": "not-a-number",
                 "price_decimals": 2, "min_quantity": "1", "min_notional": "5"},
            ]
        )

        count = await client.load_instrument_meta()

        assert count == 1
        assert "GOOD-PERP" in client._instrument_meta
        assert "BAD-PERP" not in client._instrument_meta


# =============================================================================
# EXEC-9: quantize_order helper
# =============================================================================


class TestQuantizeOrder:
    """quantize_order rounds DOWN to per-symbol precision and rejects unknown symbols."""

    def test_rounds_size_down(self, seeded_client):
        """0.12345678 with 4 qty decimals rounds DOWN to 0.1234."""
        size, _ = seeded_client.quantize_order("BTCUSD-PERP", Decimal("0.12345678"), Decimal("50000"))
        assert size == Decimal("0.1234")

    def test_rounds_price_down(self, seeded_client):
        """50000.789 with 1 price decimal rounds DOWN to 50000.7."""
        _, price = seeded_client.quantize_order("BTCUSD-PERP", Decimal("0.1"), Decimal("50000.789"))
        assert price == Decimal("50000.7")

    def test_never_rounds_up(self, seeded_client):
        """Even when the dropped tail is >= 5, ROUND_DOWN must truncate."""
        # 0.99999 with 4 decimals: nearest would round to 1.0000; ROUND_DOWN gives 0.9999.
        size, _ = seeded_client.quantize_order("BTCUSD-PERP", Decimal("0.99999"), Decimal("50000"))
        assert size == Decimal("0.9999")

    def test_accepts_float_input(self, seeded_client):
        """Floats are coerced through str() to avoid binary-float drift."""
        size, price = seeded_client.quantize_order("BTCUSD-PERP", 0.1, 50000.7)
        assert size == Decimal("0.1000")
        assert price == Decimal("50000.7")

    def test_rejects_when_cache_not_ready(self, client):
        """A fresh client without load_instrument_meta() must refuse to quantize."""
        with pytest.raises(OrderRejectedError) as exc:
            client.quantize_order("BTCUSD-PERP", Decimal("0.1"), Decimal("50000"))
        assert exc.value.code == 10001
        assert "not loaded" in exc.value.message

    def test_rejects_unknown_symbol(self, seeded_client):
        """Symbol not in cache (delisted/typo/new) must raise; never silently pass through."""
        with pytest.raises(OrderRejectedError) as exc:
            seeded_client.quantize_order("DOGEUSD-PERP", Decimal("100"), Decimal("0.1"))
        assert exc.value.code == 10001
        assert "DOGEUSD-PERP" in exc.value.message


# =============================================================================
# EXEC-9: Pre-flight min_quantity / min_notional rejection
# =============================================================================


class TestPreFlightMinValidation:
    """Orders below per-symbol minimums must be rejected before the exchange round-trip."""

    @pytest.mark.asyncio
    async def test_limit_order_below_min_quantity_rejected(self, seeded_client):
        """Quantized size 0.0000 (< min 0.0001) raises OrderRejectedError."""
        seeded_client._signed_request = AsyncMock(return_value={"order_id": "should-not-fire"})

        with pytest.raises(OrderRejectedError) as exc:
            # 0.00001 quantized to 4 decimals = 0.0000, which is below min_quantity 0.0001.
            await seeded_client.place_limit_order("BTCUSD-PERP", "buy", 0.00001, 50000.0, "oid-tiny-q")

        assert exc.value.code == 10001
        assert "min_quantity" in exc.value.message
        # And critically: the exchange was NEVER called.
        seeded_client._signed_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_limit_order_below_min_notional_rejected(self, seeded_client):
        """Quantized size * price below $10 raises OrderRejectedError pre-flight."""
        seeded_client._signed_request = AsyncMock(return_value={"order_id": "should-not-fire"})

        # 0.0001 * $50 = $0.005 notional, well under $10 floor.
        with pytest.raises(OrderRejectedError) as exc:
            await seeded_client.place_limit_order("BTCUSD-PERP", "buy", 0.0001, 50.0, "oid-tiny-n")

        assert exc.value.code == 10001
        assert "min_notional" in exc.value.message
        seeded_client._signed_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_market_order_skips_notional_when_no_reference_price(self, seeded_client):
        """Market orders without reference_price only check min_quantity, not notional."""
        seeded_client._signed_request = AsyncMock(
            return_value={"order_id": "ok", "avg_price": "50000", "status": "FILLED"}
        )

        # A tiny size that would fail min_notional if a reference price were known,
        # but passes min_quantity. Should NOT raise — exchange decides the rest.
        result = await seeded_client.place_market_order("BTCUSD-PERP", "buy", 0.0001, "oid-mkt-noref")

        assert result["order_id"] == "ok"
        seeded_client._signed_request.assert_called_once()

    @pytest.mark.asyncio
    async def test_market_order_with_reference_price_enforces_notional(self, seeded_client):
        """When reference_price is provided, min_notional IS enforced for market orders."""
        seeded_client._signed_request = AsyncMock(return_value={"order_id": "should-not-fire"})

        with pytest.raises(OrderRejectedError) as exc:
            await seeded_client.place_market_order(
                "BTCUSD-PERP", "buy", 0.0001, "oid-mkt-ref", reference_price=50.0
            )

        assert exc.value.code == 10001
        assert "min_notional" in exc.value.message
        seeded_client._signed_request.assert_not_called()


# =============================================================================
# EXEC-9: Quantization is applied to outgoing exchange request
# =============================================================================


class TestQuantizationAppliedToRequest:
    """The bytes that hit the wire must already be quantized."""

    @pytest.mark.asyncio
    async def test_limit_order_sends_quantized_quantity_and_price(self, seeded_client):
        """Sub-tick precision in caller input is truncated before the request."""
        captured = {}

        async def capture(method, params=None):
            captured["params"] = params
            return {"order_id": "ok", "status": "ACTIVE"}

        seeded_client._signed_request = AsyncMock(side_effect=capture)

        # Caller passes too-precise size/price; exchange must see the quantized form.
        # 0.123456789 at 4 qty decimals = 0.1234
        # 51234.789 at 1 price decimal = 51234.7
        await seeded_client.place_limit_order(
            "BTCUSD-PERP", "buy", 0.123456789, 51234.789, "oid-quant-lim"
        )

        assert captured["params"]["quantity"] == "0.1234"
        assert captured["params"]["price"] == "51234.7"

    @pytest.mark.asyncio
    async def test_market_order_sends_quantized_quantity(self, seeded_client):
        """Market order quantity is truncated to qty_decimals before submission."""
        captured = {}

        async def capture(method, params=None):
            captured["params"] = params
            return {"order_id": "ok", "avg_price": "0", "status": "FILLED"}

        seeded_client._signed_request = AsyncMock(side_effect=capture)

        await seeded_client.place_market_order("BTCUSD-PERP", "buy", 0.123456789, "oid-quant-mkt")

        assert captured["params"]["quantity"] == "0.1234"
        # No price field on a market order
        assert "price" not in captured["params"]


# =============================================================================
# EXEC-1: client_oid idempotency
# =============================================================================


class TestClientOidIdempotency:
    """A network retry of an order submission cannot result in two filled orders."""

    @pytest.mark.asyncio
    async def test_client_oid_forwarded_to_request(self, seeded_client):
        """The exact client_oid the caller passed must land in the outbound params."""
        captured = {}

        async def capture(method, params=None):
            captured["params"] = params
            return {"order_id": "ok", "client_oid": "oid-fwd-1", "status": "ACTIVE"}

        seeded_client._signed_request = AsyncMock(side_effect=capture)

        await seeded_client.place_limit_order(
            "BTCUSD-PERP", "buy", 0.1, 50000.0, "oid-fwd-1"
        )

        assert captured["params"]["client_oid"] == "oid-fwd-1"

    @pytest.mark.asyncio
    async def test_client_oid_stable_across_retries(self, seeded_client):
        """
        Two transient failures followed by a success: all three calls must
        carry the same client_oid. This pins the guarantee that the params
        dict is reused across attempts inside _signed_request_with_retry.
        """
        seen_oids = []

        async def fail_twice_then_succeed(method, params=None):
            seen_oids.append(params.get("client_oid"))
            if len(seen_oids) < 3:
                # Transient error format: dict with "error" in _TRANSIENT_ERRORS
                return {"error": "503", "message": "transient"}
            return {"order_id": "final", "client_oid": params.get("client_oid"), "status": "ACTIVE"}

        seeded_client._signed_request = AsyncMock(side_effect=fail_twice_then_succeed)

        # Patch asyncio.sleep so retry backoff doesn't slow the test
        with patch("Fast_Swarm.exchanges.cryptocom_rest.asyncio.sleep", new=AsyncMock()):
            result = await seeded_client.place_limit_order(
                "BTCUSD-PERP", "buy", 0.1, 50000.0, "oid-stable-xyz"
            )

        assert len(seen_oids) == 3
        assert all(oid == "oid-stable-xyz" for oid in seen_oids)
        assert result["order_id"] == "final"
        assert result["client_oid"] == "oid-stable-xyz"

    @pytest.mark.asyncio
    async def test_response_oid_mismatch_raises_99999(self, seeded_client):
        """
        Exchange echoing a different client_oid is a serious integrity
        violation — must raise OrderRejectedError(code=99999), not silently
        accept the response.
        """
        seeded_client._signed_request = AsyncMock(
            return_value={
                "order_id": "ok",
                "client_oid": "oid-WRONG-echo",
                "status": "ACTIVE",
            }
        )

        with pytest.raises(OrderRejectedError) as exc:
            await seeded_client.place_limit_order(
                "BTCUSD-PERP", "buy", 0.1, 50000.0, "oid-sent-correct"
            )

        assert exc.value.code == 99999
        assert "client_oid mismatch" in exc.value.message
        assert "oid-sent-correct" in exc.value.message
        assert "oid-WRONG-echo" in exc.value.message

    @pytest.mark.asyncio
    async def test_stop_loss_forwards_required_params(self, seeded_client):
        """STOP_LOSS request must carry type, ref_price, ref_price_type, client_oid, quantity."""
        captured = {}

        async def capture(method, params=None):
            captured["params"] = params
            return {
                "order_id": "stop-001",
                "client_oid": "oid-stop-fwd",
                "status": "ACTIVE",
            }

        seeded_client._signed_request = AsyncMock(side_effect=capture)

        result = await seeded_client.place_stop_loss_order(
            "BTCUSD-PERP",
            side="sell",
            size=0.1,
            trigger_price=48000.0,
            client_oid="oid-stop-fwd",
        )

        params = captured["params"]
        assert params["type"] == "STOP_LOSS"
        assert params["side"] == "SELL"
        assert params["quantity"] == "0.1000"
        assert params["ref_price"] == "48000.0"
        assert params["ref_price_type"] == "MARK_PRICE"
        assert params["client_oid"] == "oid-stop-fwd"
        assert result["order_id"] == "stop-001"
        assert result["type"] == "stop_loss"
        assert result["trigger_price"] == 48000.0

    @pytest.mark.asyncio
    async def test_stop_loss_quantizes_size_and_trigger_down(self, seeded_client):
        """Both size and trigger price are truncated to per-symbol precision."""
        captured = {}

        async def capture(method, params=None):
            captured["params"] = params
            return {"order_id": "ok", "client_oid": "oid-stop-q", "status": "ACTIVE"}

        seeded_client._signed_request = AsyncMock(side_effect=capture)

        # 0.99999 size with 4-decimal qty → 0.9999 (ROUND_DOWN, never up)
        # 48000.789 trigger with 1-decimal price → 48000.7
        await seeded_client.place_stop_loss_order(
            "BTCUSD-PERP", "sell", 0.99999, 48000.789, "oid-stop-q"
        )

        assert captured["params"]["quantity"] == "0.9999"
        assert captured["params"]["ref_price"] == "48000.7"

    @pytest.mark.asyncio
    async def test_stop_loss_rejects_unknown_symbol(self, seeded_client):
        """Stop on a symbol not in the precision cache must reject pre-flight."""
        with pytest.raises(OrderRejectedError) as exc:
            await seeded_client.place_stop_loss_order(
                "NEVERHEARDOF-PERP", "sell", 0.1, 100.0, "oid-stop-unknown"
            )
        assert exc.value.code == 10001

    @pytest.mark.asyncio
    async def test_stop_loss_rejects_below_min_quantity(self, seeded_client):
        """Stop too small for the symbol's min_quantity rejects without exchange round-trip."""
        seeded_client._signed_request = AsyncMock(return_value={"order_id": "should-not-fire"})

        with pytest.raises(OrderRejectedError) as exc:
            # 0.00001 quantizes to 0.0000, below min 0.0001
            await seeded_client.place_stop_loss_order(
                "BTCUSD-PERP", "sell", 0.00001, 48000.0, "oid-stop-tiny"
            )
        assert exc.value.code == 10001
        assert "min_quantity" in exc.value.message
        seeded_client._signed_request.assert_not_called()

    @pytest.mark.asyncio
    async def test_stop_loss_response_oid_mismatch_raises_99999(self, seeded_client):
        """Response client_oid mismatch on a stop must raise the same 99999 as place_*_order."""
        seeded_client._signed_request = AsyncMock(
            return_value={
                "order_id": "stop-x",
                "client_oid": "oid-WRONG",
                "status": "ACTIVE",
            }
        )

        with pytest.raises(OrderRejectedError) as exc:
            await seeded_client.place_stop_loss_order(
                "BTCUSD-PERP", "sell", 0.1, 48000.0, "oid-stop-correct"
            )
        assert exc.value.code == 99999

    @pytest.mark.asyncio
    async def test_missing_response_oid_is_tolerated(self, seeded_client):
        """
        Some exchange responses omit client_oid (minimal-success shape).
        Treat absence as "no claim made" and pass through; only an explicit
        mismatch fails. The returned dict still carries the sent client_oid
        so the caller can write it to the trade record either way.
        """
        seeded_client._signed_request = AsyncMock(
            return_value={"order_id": "ok", "status": "ACTIVE"}
            # No client_oid in response
        )

        result = await seeded_client.place_limit_order(
            "BTCUSD-PERP", "buy", 0.1, 50000.0, "oid-fallback-1"
        )

        assert result["client_oid"] == "oid-fallback-1"
        assert result["order_id"] == "ok"
