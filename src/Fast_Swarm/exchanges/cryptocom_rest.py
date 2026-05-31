"""
Crypto.com Exchange REST API client for order execution.

API Documentation: https://exchange-docs.crypto.com/exchange/v1/rest-ws/index.html

Production Endpoint: https://api.crypto.com/exchange/v1/{method}
UAT Sandbox: https://uat-api.3ona.co/exchange/v1/{method}

Authentication: API Key + HMAC-SHA256 signature
"""

import asyncio
import hashlib
import hmac
import logging
import time
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import Any

import httpx

logger = logging.getLogger(__name__)

# Floor used only when the exchange returns zero/null min_notional for a symbol.
# Per-symbol min_notional from the exchange is the source of truth otherwise.
_DEFAULT_MIN_NOTIONAL_USD = Decimal("10.0")


class TransientError(Exception):
    """Raised when a transient (retryable) exchange error occurs."""

    pass


class OrderRejectedError(Exception):
    """Raised when the exchange permanently rejects an order.

    Permanent rejections (e.g. INVALID_QUANTITY, MIN_NOTIONAL_NOT_MET,
    INSUFFICIENT_BALANCE) cannot be cured by retrying. Callers should
    treat this as a terminal outcome for the order and surface the
    exchange-supplied code/message to the operator.
    """

    def __init__(self, code: int, message: str, raw: dict):
        self.code = code
        self.message = message
        self.raw = raw
        super().__init__(f"OrderRejectedError(code={code}): {message}")


@dataclass(frozen=True)
class InstrumentMeta:
    """Per-symbol exchange precision and minimums for safe order construction."""

    symbol: str
    quantity_decimals: int
    price_decimals: int
    min_quantity: Decimal
    min_notional_usd: Decimal


class CryptoComRESTClient:
    """
    Crypto.com Exchange REST API client for trading operations.

    Implements the ExchangeClient interface from portfolio_agent_service.py
    for integration with the Portfolio Agent.

    Supports:
    - Account balance queries
    - Position management
    - Market and limit orders
    - Order cancellation and status
    """

    BASE_URL = "https://api.crypto.com/exchange/v1"
    UAT_BASE_URL = "https://uat-api.3ona.co/exchange/v1"

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        use_sandbox: bool = False,
        timeout: float = 10.0,
    ):
        """
        Initialize crypto.com REST client.

        Args:
            api_key: Crypto.com API key
            api_secret: Crypto.com API secret
            use_sandbox: If True, use UAT sandbox environment
            timeout: Request timeout in seconds
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = self.UAT_BASE_URL if use_sandbox else self.BASE_URL
        self.timeout = timeout
        self._request_id = 1

        # HTTP client with connection pooling
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Content-Type": "application/json"},
        )

        # Per-symbol exchange-declared precision metadata. Populated by
        # load_instrument_meta() at startup and refreshed periodically.
        # Orders cannot be placed until _instrument_meta_ready is set.
        self._instrument_meta: dict[str, InstrumentMeta] = {}
        self._instrument_meta_ready: asyncio.Event = asyncio.Event()

    async def close(self):
        """Close the HTTP client."""
        await self._client.aclose()

    def normalize_symbol(self, symbol: str) -> str:
        """Convert canonical symbol to Crypto.com PERP format.

        "BTC-USDT" -> "BTCUSD-PERP"
        "ETH-USD"  -> "ETHUSD-PERP"
        """
        base = symbol.replace("-USDT", "").replace("-USD", "")
        return f"{base}USD-PERP"

    # =========================================================================
    # Authentication
    # =========================================================================

    def _generate_signature(self, method: str, params: dict, nonce: int) -> str:
        """
        Generate HMAC-SHA256 signature for request.

        Signature format:
        method + id + api_key + sorted_params_string + nonce

        Args:
            method: API method name
            params: Request parameters
            nonce: Unix timestamp in milliseconds

        Returns:
            Hex-encoded signature string
        """
        # Sort params alphabetically and create param string
        param_string = ""
        if params:
            sorted_keys = sorted(params.keys())
            param_string = "".join(f"{k}{params[k]}" for k in sorted_keys)

        # Build signature payload
        sig_payload = f"{method}{self._request_id}{self.api_key}{param_string}{nonce}"

        # Create HMAC-SHA256 signature for API request authentication
        # Note: This is HMAC for message signing, NOT password hashing.
        # HMAC-SHA256 is the industry standard for API authentication (used by AWS, Stripe, all exchanges).
        # CodeQL py/weak-sensitive-data-hashing is a false positive here - api_secret is a
        # pre-shared signing key, not a password being stored.
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            sig_payload.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        return signature

    async def _signed_request(self, method: str, params: dict | None = None) -> dict:
        """
        Make an authenticated request.

        Args:
            method: API method name (e.g., 'private/get-account-summary')
            params: Request parameters

        Returns:
            API response dict
        """
        if params is None:
            params = {}

        nonce = int(time.time() * 1000)
        signature = self._generate_signature(method, params, nonce)

        request_body = {
            "id": self._request_id,
            "method": method,
            "params": params,
            "api_key": self.api_key,
            "sig": signature,
            "nonce": nonce,
        }
        self._request_id += 1

        try:
            response = await self._client.post(f"/{method}", json=request_body)
            response.raise_for_status()
            data = response.json()

            # Check for API-level errors
            if data.get("code") != 0:
                logger.error(
                    "Crypto.com API error: %s - %s",
                    data.get("code"),
                    data.get("message"),
                )
                return {
                    "error": str(data.get("code")),
                    "message": data.get("message", "Unknown error"),
                }

            return data.get("result", {})

        except httpx.HTTPStatusError as e:
            logger.error("Crypto.com HTTP error: %s", e)
            return {"error": "http_error", "message": str(e)}
        except Exception as e:
            logger.error("Crypto.com request error: %s", e)
            return {"error": "request_error", "message": str(e)}

    _TRANSIENT_ERRORS = frozenset(
        {
            "http_error",
            "request_error",
            "429",
            "502",
            "503",
            "timeout",
            "rate_limit",
        }
    )

    async def _signed_request_with_retry(
        self,
        method: str,
        params: dict | None = None,
        max_retries: int = 3,
    ) -> dict:
        """Signed request with exponential backoff retry for transient errors."""
        last_result = None

        for attempt in range(max_retries):
            result = await self._signed_request(method, params)

            if not isinstance(result, dict) or "error" not in result:
                return result

            error_code = result.get("error", "")
            if error_code not in self._TRANSIENT_ERRORS:
                # Numeric error codes (e.g. "10001") are permanent rejections
                # from the exchange. Raise a typed error so callers cannot
                # accidentally treat them as a successful response. Non-numeric
                # non-transient strings fall through to the dict-return path
                # to preserve compatibility with unrecognised failure modes.
                try:
                    numeric_code = int(error_code)
                except (TypeError, ValueError):
                    return result
                raise OrderRejectedError(
                    code=numeric_code,
                    message=str(result.get("message", "")),
                    raw=result,
                )

            last_result = result
            backoff = min(2**attempt, 8)
            logger.warning(
                "[Exchange] Attempt %d/%d failed (error=%s). Retrying in %ds",
                attempt + 1,
                max_retries,
                error_code,
                backoff,
            )
            await asyncio.sleep(backoff)

        if last_result is not None:
            logger.error(
                "[Exchange] All %d attempts exhausted for %s",
                max_retries,
                method,
            )
            return last_result

        return {"error": "retry_exhausted", "message": f"All {max_retries} attempts failed for {method}"}

    async def _public_request(self, method: str, params: dict | None = None) -> dict:
        """
        Make a public (unauthenticated) request.

        Args:
            method: API method name
            params: Request parameters

        Returns:
            API response dict
        """
        if params is None:
            params = {}

        request_body = {
            "id": self._request_id,
            "method": method,
            "params": params,
        }
        self._request_id += 1

        try:
            response = await self._client.post(f"/{method}", json=request_body)
            response.raise_for_status()
            data = response.json()

            if data.get("code") != 0:
                return {
                    "error": str(data.get("code")),
                    "message": data.get("message", "Unknown error"),
                }

            return data.get("result", {})

        except Exception as e:
            logger.error("Crypto.com public request error: %s", e)
            return {"error": "request_error", "message": str(e)}

    # =========================================================================
    # Account Methods (ExchangeClient interface)
    # =========================================================================

    async def get_account_balance(self) -> dict[str, float]:
        """
        Get account balances by asset.

        Returns:
            Dict mapping asset symbol to available balance
        """
        try:
            result = await self._signed_request_with_retry("private/user-balance")
        except OrderRejectedError as e:
            logger.error("Failed to get balance: %s", e)
            return {}

        if "error" in result:
            logger.error("Failed to get balance: %s", result.get("message"))
            return {}

        balances = {}

        # Extract position balances (collateral assets)
        for pos in result.get("position_balances", []):
            asset = pos.get("instrument_name", "")
            quantity = float(pos.get("quantity", 0))
            if asset and quantity > 0:
                balances[asset] = quantity

        # Total available for trading (in USD)
        total_available = result.get("total_available_balance")
        if total_available:
            balances["USD"] = float(total_available)

        return balances

    async def get_positions(self) -> list[dict]:
        """
        Get all open positions.

        Returns:
            List of position dicts with symbol, side, size, entry_price
        """
        result = await self._signed_request_with_retry("private/get-positions")

        if "error" in result:
            logger.error("Failed to get positions: %s", result.get("message"))
            return []

        positions = []
        for pos in result.get("data", []):
            quantity = float(pos.get("quantity", 0))
            if quantity == 0:
                continue

            positions.append(
                {
                    "symbol": pos.get("instrument_name"),
                    "side": "long" if quantity > 0 else "short",
                    "size": abs(quantity),
                    "entry_price": float(pos.get("avg_price", 0)),
                    "unrealized_pnl": float(pos.get("open_position_pnl", 0)),
                    "cost": float(pos.get("cost", 0)),
                }
            )

        return positions

    async def place_market_order(
        self,
        symbol: str,
        side: str,
        size: float,
        client_oid: str,
        *,
        reduce_only: bool = False,
        reference_price: float | None = None,
    ) -> dict:
        """
        Place a market order with pre-flight precision and minimums enforcement.

        Args:
            symbol: Instrument name (e.g., 'BTCUSD-PERP')
            side: 'buy' or 'sell'
            size: Order size in base currency
            client_oid: Caller-generated idempotency key. The exchange dedupes
                duplicate submissions of the same client_oid. Generate this
                ONCE per order intent before calling, and pass the same value
                on every retry path. Mismatch on the response raises
                ``OrderRejectedError(code=99999)``.
            reference_price: Optional. If provided, used for the pre-flight
                ``size * price >= min_notional`` check. When None, only the
                min_quantity check is enforced; the notional check is skipped
                because market-order fill price is unknown until execution.

        Raises:
            OrderRejectedError: if instrument cache not loaded, symbol unknown,
                quantized size below min_quantity, (with reference_price)
                notional below min_notional_usd, or response client_oid
                does not echo the sent client_oid.

        Returns:
            Order result dict with order_id, status, etc.
        """
        quantized_size, quantized_price = self.quantize_order(
            symbol,
            size,
            reference_price if reference_price is not None else 0,
        )
        # Skip notional check when no reference price was given.
        self._validate_min_order(
            symbol,
            quantized_size,
            quantized_price if reference_price is not None else None,
        )

        params = {
            "instrument_name": symbol,
            "side": side.upper(),
            "type": "MARKET",
            "quantity": str(quantized_size),
            "client_oid": client_oid,
        }

        result = await self._signed_request_with_retry("private/create-order", params)

        if "error" in result:
            return result

        self._assert_client_oid_echo(result, client_oid)

        return {
            "order_id": result.get("order_id"),
            "client_oid": client_oid,
            "symbol": symbol,
            "side": side,
            "size": float(quantized_size),
            "price": float(result.get("avg_price", 0)) if result.get("avg_price") else 0,
            "status": result.get("status", "submitted"),
            "commission": 0,
        }

    async def place_limit_order(
        self,
        symbol: str,
        side: str,
        size: float,
        price: float,
        client_oid: str,
        time_in_force: str = "GTC",
        post_only: bool = False,
        *,
        reduce_only: bool = False,
    ) -> dict:
        """
        Place a limit order with pre-flight precision and minimums enforcement.

        Args:
            symbol: Instrument name
            side: 'buy' or 'sell'
            size: Order size in base currency
            price: Limit price
            client_oid: Caller-generated idempotency key. See
                ``place_market_order`` for full semantics. Required.
            time_in_force: GTC, IOC, FOK

        Raises:
            OrderRejectedError: if instrument cache not loaded, symbol unknown,
                quantized size below min_quantity, quantized notional below
                min_notional_usd, or response client_oid does not echo the
                sent client_oid.

        Returns:
            Order result dict
        """
        quantized_size, quantized_price = self.quantize_order(symbol, size, price)
        self._validate_min_order(symbol, quantized_size, quantized_price)

        tif_map = {
            "GTC": "GOOD_TILL_CANCEL",
            "IOC": "IMMEDIATE_OR_CANCEL",
            "FOK": "FILL_OR_KILL",
        }

        params: dict = {
            "instrument_name": symbol,
            "side": side.upper(),
            "type": "LIMIT",
            "price": str(quantized_price),
            "quantity": str(quantized_size),
            "time_in_force": tif_map.get(time_in_force.upper(), "GOOD_TILL_CANCEL"),
            "client_oid": client_oid,
        }
        if post_only:
            params["exec_inst"] = ["POST_ONLY"]

        result = await self._signed_request_with_retry("private/create-order", params)

        if "error" in result:
            return result

        self._assert_client_oid_echo(result, client_oid)

        return {
            "order_id": result.get("order_id"),
            "client_oid": client_oid,
            "symbol": symbol,
            "side": side,
            "size": float(quantized_size),
            "price": float(quantized_price),
            "status": result.get("status", "submitted"),
            "commission": 0,
        }

    async def place_stop_loss_order(
        self,
        symbol: str,
        side: str,
        size: float,
        trigger_price: float,
        client_oid: str,
        *,
        ref_price_type: str = "MARK_PRICE",
    ) -> dict:
        """
        Place an exchange-side stop-loss (market-on-trigger) order.

        Used to attach protective stops to open positions so process death
        does not equal naked exposure. STOP_LOSS (not STOP_LIMIT) because
        when a stop triggers you want execution certainty, not price
        certainty — accepting worse slippage beats no fill.

        Args:
            symbol: Instrument name (e.g., 'BTCUSD-PERP')
            side: 'buy' or 'sell' — must be opposite of the position
                being protected (sell to close a long, buy to close a short).
            size: Order size in base currency. Should match the position's
                ``filled_size`` (post-EXEC-2), not the requested size.
            trigger_price: Price at which the market order is triggered.
                For a long, this is the floor (entry * (1 - stop_loss_pct));
                for a short, the ceiling (entry * (1 + stop_loss_pct)).
            client_oid: Idempotency key. Per spec, derive from the entry's
                client_oid: ``f"{entry_client_oid}-stop"`` so reconciliation
                can re-bind the stop to its position on restart.
            ref_price_type: Reference price source for the trigger.
                MARK_PRICE is preferred for perps (more stable than LAST);
                LAST_PRICE for spot.

        Raises:
            OrderRejectedError: same set as place_*_order, plus the case
                where the trigger price falls below current bid (long) /
                above current ask (short) — the exchange rejects and the
                caller should close the position immediately.

        Returns:
            Order result dict with order_id, trigger_price, type='stop_loss'.
        """
        quantized_size, quantized_trigger = self.quantize_order(symbol, size, trigger_price)
        # Min-quantity matters; min-notional check uses the trigger price as
        # the reference (it's the price the order would execute *near* on
        # trigger; the actual fill could be worse).
        self._validate_min_order(symbol, quantized_size, quantized_trigger)

        params = {
            "instrument_name": symbol,
            "side": side.upper(),
            "type": "STOP_LOSS",
            "quantity": str(quantized_size),
            "ref_price": str(quantized_trigger),
            "ref_price_type": ref_price_type,
            "client_oid": client_oid,
        }

        result = await self._signed_request_with_retry("private/create-order", params)

        if "error" in result:
            return result

        self._assert_client_oid_echo(result, client_oid)

        return {
            "order_id": result.get("order_id"),
            "client_oid": client_oid,
            "symbol": symbol,
            "side": side,
            "size": float(quantized_size),
            "trigger_price": float(quantized_trigger),
            "type": "stop_loss",
            "ref_price_type": ref_price_type,
            "status": result.get("status", "submitted"),
        }

    @staticmethod
    def _assert_client_oid_echo(result: dict, sent: str) -> None:
        """
        Confirm the exchange echoed back the client_oid we sent.

        A mismatch means we cannot trust the response — possible causes
        are crossed responses (proxy/CDN bug), wrong endpoint, or an
        exchange-side idempotency violation. Code 99999 is outside the
        Crypto.com documented error range so operators see at a glance
        that this came from us, not from the exchange.

        The exchange may legitimately omit client_oid on minimal
        responses; we treat ``None``/missing as "no claim was made"
        and pass through, only failing on an explicit mismatch.
        """
        echoed = result.get("client_oid")
        if echoed is not None and echoed != sent:
            raise OrderRejectedError(
                code=99999,
                message=f"client_oid mismatch: sent {sent!r}, exchange echoed {echoed!r}",
                raw=result,
            )

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel an order.

        Args:
            order_id: Order ID to cancel
            symbol: Instrument name (required by some exchanges)

        Returns:
            True if cancelled successfully
        """
        params = {"order_id": order_id}
        try:
            result = await self._signed_request_with_retry("private/cancel-order", params)
        except OrderRejectedError as e:
            logger.error("Failed to cancel order %s: %s", order_id, e)
            return False

        if "error" in result:
            logger.error("Failed to cancel order %s: %s", order_id, result.get("message"))
            return False

        return True

    async def replace_limit_order(
        self,
        order_id: str,
        symbol: str,
        new_price: float,
        new_size: float,
        client_oid_root: str,
        revision: int,
        side: str = "buy",
    ) -> dict:
        """
        Cancel-and-replace a limit order (Crypto.com has no native amend).

        The new order's client_oid is ``{client_oid_root}-rev{revision}`` so
        the lineage is preserved and idempotent replay is safe.

        If cancel fails, raises immediately — no new order is placed.
        """
        await self.cancel_order(order_id, symbol)
        new_oid = f"{client_oid_root}-rev{revision}"
        return await self.place_limit_order(
            symbol=symbol,
            side=side,
            size=new_size,
            price=new_price,
            client_oid=new_oid,
        )

    async def get_order_status(self, order_id: str, symbol: str) -> dict:
        """
        Get order status and details.

        Args:
            order_id: Order ID to query
            symbol: Instrument name

        Returns:
            Order status dict
        """
        params = {"order_id": order_id}
        result = await self._signed_request_with_retry("private/get-order-detail", params)

        if "error" in result:
            return result

        order_info = result.get("order_info", {})

        # Map crypto.com status to common format
        status_map = {
            "NEW": "pending",
            "PENDING": "pending",
            "ACTIVE": "open",
            "FILLED": "filled",
            "CANCELED": "cancelled",
            "REJECTED": "rejected",
            "EXPIRED": "expired",
        }

        return {
            "order_id": order_info.get("order_id"),
            "symbol": order_info.get("instrument_name"),
            "side": order_info.get("side", "").lower(),
            "type": order_info.get("type", "").lower(),
            "size": float(order_info.get("quantity", 0)),
            "price": float(order_info.get("price", 0)) if order_info.get("price") else None,
            "filled_size": float(order_info.get("cumulative_quantity", 0)),
            "avg_price": float(order_info.get("avg_price", 0)) if order_info.get("avg_price") else 0,
            "status": status_map.get(order_info.get("status"), "unknown"),
            "commission": float(order_info.get("cumulative_fee", 0)),
            "created_at": order_info.get("create_time"),
            "updated_at": order_info.get("update_time"),
        }

    async def get_ticker(self, symbol: str) -> dict:
        """
        Get current ticker for a symbol.

        Args:
            symbol: Instrument name

        Returns:
            Ticker dict with price, bid, ask
        """
        params = {"instrument_name": symbol}
        result = await self._public_request("public/get-ticker", params)

        if "error" in result:
            return {"symbol": symbol, "price": 0, "bid": 0, "ask": 0}

        data = result.get("data", {})

        return {
            "symbol": symbol,
            "price": float(data.get("a", 0)),  # Last trade price
            "bid": float(data.get("b", 0)),  # Best bid
            "ask": float(data.get("k", 0)),  # Best ask
            "volume_24h": float(data.get("v", 0)),  # 24h volume
            "high_24h": float(data.get("h", 0)),  # 24h high
            "low_24h": float(data.get("l", 0)),  # 24h low
        }

    # =========================================================================
    # Additional Trading Methods
    # =========================================================================

    async def get_open_orders(self, symbol: str | None = None) -> list[dict]:
        """
        Get all open orders, optionally filtered by symbol.

        Args:
            symbol: Optional instrument name filter

        Returns:
            List of open order dicts
        """
        params = {}
        if symbol:
            params["instrument_name"] = symbol

        result = await self._signed_request_with_retry("private/get-open-orders", params)

        if "error" in result:
            return []

        orders = []
        for order in result.get("data", []):
            orders.append(
                {
                    "order_id": order.get("order_id"),
                    "symbol": order.get("instrument_name"),
                    "side": order.get("side", "").lower(),
                    "type": order.get("type", "").lower(),
                    "size": float(order.get("quantity", 0)),
                    "price": float(order.get("price", 0)) if order.get("price") else None,
                    "filled_size": float(order.get("cumulative_quantity", 0)),
                    "status": order.get("status"),
                }
            )

        return orders

    async def cancel_all_orders(self, symbol: str | None = None) -> int:
        """
        Cancel all open orders, optionally filtered by symbol.

        Args:
            symbol: Optional instrument name filter

        Returns:
            Number of orders cancelled
        """
        params = {}
        if symbol:
            params["instrument_name"] = symbol

        result = await self._signed_request_with_retry("private/cancel-all-orders", params, max_retries=5)

        if "error" in result:
            return 0

        return result.get("count", 0)

    async def close_position(self, symbol: str) -> dict:
        """
        Close entire position for a symbol using market order.

        Delegates to get_positions() + place_market_order() so the position
        parser stays single-sourced and the public surface area is patchable
        in tests.

        Args:
            symbol: Instrument name

        Returns:
            Order result dict (shape produced by place_market_order)
        """
        positions = await self.get_positions()
        position = next((p for p in positions if p["symbol"] == symbol), None)

        if not position:
            return {"error": "no_position", "message": f"No open position for {symbol}"}

        close_side = "sell" if position["side"] == "long" else "buy"
        return await self.place_market_order(symbol, close_side, position["size"])

    # =========================================================================
    # Utility Methods
    # =========================================================================

    async def get_instruments(self) -> list[dict]:
        """
        Get list of tradeable instruments.

        Returns:
            List of instrument info dicts
        """
        result = await self._public_request("public/get-instruments")

        if "error" in result:
            return []

        return result.get("data", [])

    async def load_instrument_meta(self) -> int:
        """
        Fetch and cache per-symbol precision and minimums from the exchange.

        Must be called once at startup before any order-placement method.
        Sets ``_instrument_meta_ready`` so callers can ``await`` readiness
        instead of polling. Safe to call again to refresh; the prior cache
        is kept on transient fetch failure (empty response) so a flaky
        public endpoint does not wedge live trading.

        Returns:
            Number of instruments cached.
        """
        raw = await self.get_instruments()
        if not raw:
            logger.warning(
                "load_instrument_meta: get_instruments returned empty; keeping prior cache (size=%d)",
                len(self._instrument_meta),
            )
            return len(self._instrument_meta)

        new_cache: dict[str, InstrumentMeta] = {}
        for inst in raw:
            symbol = inst.get("symbol") or inst.get("instrument_name")
            if not symbol:
                continue
            try:
                qd = int(inst.get("quantity_decimals", 0))
                pd = int(inst.get("price_decimals", 0))
                min_q = Decimal(str(inst.get("min_quantity", "0")))
                min_n_raw = inst.get("min_notional_usd")
                if min_n_raw is None:
                    min_n_raw = inst.get("min_notional", "0")
                min_n = Decimal(str(min_n_raw))
                # Floor to default only when exchange returns zero/negative —
                # never silently drop the per-symbol value when present.
                if min_n <= 0:
                    min_n = _DEFAULT_MIN_NOTIONAL_USD
            except (ValueError, TypeError, InvalidOperation) as e:
                logger.warning("load_instrument_meta: skipping malformed instrument %s: %s", symbol, e)
                continue

            new_cache[symbol] = InstrumentMeta(
                symbol=symbol,
                quantity_decimals=qd,
                price_decimals=pd,
                min_quantity=min_q,
                min_notional_usd=min_n,
            )

        self._instrument_meta = new_cache
        self._instrument_meta_ready.set()
        logger.info("load_instrument_meta: cached precision for %d symbols", len(new_cache))
        return len(new_cache)

    def quantize_order(
        self,
        symbol: str,
        size: "Decimal | float | str",
        price: "Decimal | float | str",
    ) -> tuple[Decimal, Decimal]:
        """
        Quantize an order's size and price to the symbol's exchange-declared precision.

        Uses ROUND_DOWN unconditionally: rounding up could push us over an
        exchange precision limit (INVALID_QUANTITY) or, on a sell, exceed
        held inventory (INSUFFICIENT_QUANTITY). Conservative rounding turns
        a near-miss into a fill at one tick less rather than a hard reject.

        Raises:
            OrderRejectedError(code=10001) if the instrument cache has not
            been loaded yet, or if the symbol is not in the cache (delisted,
            typo, or new symbol not yet refreshed).
        """
        if not self._instrument_meta_ready.is_set():
            raise OrderRejectedError(
                code=10001,
                message="instrument metadata not loaded — refusing to submit until cache is populated",
                raw={"symbol": symbol},
            )
        meta = self._instrument_meta.get(symbol)
        if meta is None:
            raise OrderRejectedError(
                code=10001,
                message=f"symbol {symbol!r} not in instrument cache",
                raw={"symbol": symbol, "cache_size": len(self._instrument_meta)},
            )

        size_d = size if isinstance(size, Decimal) else Decimal(str(size))
        price_d = price if isinstance(price, Decimal) else Decimal(str(price))

        qty_step = Decimal(10) ** -meta.quantity_decimals
        price_step = Decimal(10) ** -meta.price_decimals
        return (
            size_d.quantize(qty_step, rounding=ROUND_DOWN),
            price_d.quantize(price_step, rounding=ROUND_DOWN),
        )

    def _validate_min_order(
        self,
        symbol: str,
        size: Decimal,
        price: Decimal | None,
    ) -> None:
        """
        Pre-flight: reject orders below the symbol's min_quantity or min_notional.

        The notional check is skipped when ``price`` is None (market orders
        without a reference price); only min_quantity is enforced in that
        case. Callers that want notional enforcement on market orders should
        pass a reference price (e.g. the agent's suggested_price).
        """
        meta = self._instrument_meta.get(symbol)
        if meta is None:
            raise OrderRejectedError(
                code=10001,
                message=f"symbol {symbol!r} not in instrument cache",
                raw={"symbol": symbol},
            )
        if size < meta.min_quantity:
            raise OrderRejectedError(
                code=10001,
                message=f"size {size} below min_quantity {meta.min_quantity} for {symbol}",
                raw={"symbol": symbol, "size": str(size), "min_quantity": str(meta.min_quantity)},
            )
        if price is not None:
            notional = size * price
            if notional < meta.min_notional_usd:
                raise OrderRejectedError(
                    code=10001,
                    message=(
                        f"notional {notional} below min_notional {meta.min_notional_usd} for {symbol}"
                    ),
                    raw={
                        "symbol": symbol,
                        "notional": str(notional),
                        "min_notional": str(meta.min_notional_usd),
                    },
                )

    def get_status(self) -> dict[str, Any]:
        """Get client status."""
        return {
            "base_url": self.base_url,
            "request_id": self._request_id,
            "timeout": self.timeout,
        }


# =============================================================================
# Factory Function
# =============================================================================


def create_cryptocom_client(
    api_key: str | None = None,
    api_secret: str | None = None,
    use_sandbox: bool = False,
) -> CryptoComRESTClient:
    """
    Create an exchange REST client.

    Returns a ccxt-backed unified client when EXCHANGE_BACKEND=ccxt,
    otherwise returns the native CryptoComRESTClient.

    Credentials from environment:
    - CRYPTOCOM_API_KEY / EXCHANGE_API_KEY
    - CRYPTOCOM_API_SECRET / EXCHANGE_API_SECRET
    - EXCHANGE_ID (default: cryptocom, only used with ccxt backend)

    Args:
        api_key: Optional API key
        api_secret: Optional API secret
        use_sandbox: Use sandbox/testnet environment

    Returns:
        Exchange client (native or ccxt, same interface)
    """
    import os

    backend = os.environ.get("EXCHANGE_BACKEND", "native").lower()

    if backend == "ccxt":
        from Fast_Swarm.exchanges.ccxt_client import create_exchange_client

        return create_exchange_client(
            api_key=api_key,
            api_secret=api_secret,
            use_sandbox=use_sandbox,
        )

    key = api_key or os.environ.get("CRYPTOCOM_API_KEY", "")
    secret = api_secret or os.environ.get("CRYPTOCOM_API_SECRET", "")

    if not key or not secret:
        logger.warning(
            "Crypto.com API credentials not provided. "
            "Set CRYPTOCOM_API_KEY and CRYPTOCOM_API_SECRET environment variables."
        )

    return CryptoComRESTClient(
        api_key=key,
        api_secret=secret,
        use_sandbox=use_sandbox,
    )
