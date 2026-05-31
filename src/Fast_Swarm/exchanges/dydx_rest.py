"""
dYdX v4 Perpetuals REST trading client.

API: https://docs.dydx.xyz/
Indexer REST: https://indexer.dydx.trade/v4   (mainnet)
              https://indexer.v4testnet.dydx.exchange/v4  (testnet)

Authentication: Cosmos mnemonic -> Wallet -> signed gRPC transactions via NodeClient.
This is fundamentally different from API-key/HMAC exchanges: orders are signed
transactions broadcast to the dYdX chain, not REST API calls.

Dependencies (add to Dockerfile):
    dydx-v4-client>=1.1.0

Interface mirrors cryptocom_rest.CryptoComRESTClient so the exchange router
can swap between them transparently.
"""

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from typing import Any

logger = logging.getLogger(__name__)

# Floor notional check — same as Crypto.com client.
_DEFAULT_MIN_NOTIONAL_USD = Decimal("10.0")

# Number of blocks ahead to use for good_til_block on SHORT_TERM orders.
# dYdX block time is ~2s so 20 blocks = ~40 seconds. SHORT_TERM orders
# must have good_til_block <= current_block + 20 per protocol rules.
_GOOD_TIL_BLOCK_OFFSET = 18

try:
    from dydx_v4_client import MAX_CLIENT_ID, OrderFlags
    from dydx_v4_client.indexer.rest.constants import OrderType
    from dydx_v4_client.indexer.rest.indexer_client import IndexerClient
    from dydx_v4_client.network import MAINNET, TESTNET
    from dydx_v4_client.node.client import NodeClient
    from dydx_v4_client.node.market import Market
    from dydx_v4_client.wallet import Wallet
    from v4_proto.dydxprotocol.clob.order_pb2 import Order

    _SDK_AVAILABLE = True
except ImportError:
    _SDK_AVAILABLE = False
    # Stubs so the module can be imported without the SDK.
    # Methods that need the SDK will raise ImportError at call time.
    MAX_CLIENT_ID = 2**32
    OrderFlags = None
    OrderType = None
    IndexerClient = None
    MAINNET = None
    TESTNET = None
    NodeClient = None
    Market = None
    Wallet = None
    Order = None


# =============================================================================
# Error types (same taxonomy as cryptocom_rest.py)
# =============================================================================


class TransientError(Exception):
    """Retryable exchange error (network issue, rate limit, timeout)."""


class OrderRejectedError(Exception):
    """Permanent rejection — do not retry, surface to operator."""

    def __init__(self, code: int, message: str, raw: dict[str, Any]) -> None:
        self.code = code
        self.message = message
        self.raw = raw
        super().__init__(f"OrderRejectedError(code={code}): {message}")


# =============================================================================
# Instrument metadata
# =============================================================================


@dataclass(frozen=True)
class InstrumentMeta:
    """Per-symbol exchange precision and minimums."""

    symbol: str
    quantity_decimals: int
    price_decimals: int
    min_quantity: Decimal
    min_notional_usd: Decimal


# =============================================================================
# Client
# =============================================================================


class DydxRESTClient:
    """
    dYdX v4 perpetuals trading client.

    Usage:
        client = DydxRESTClient(mnemonic=..., address=..., use_testnet=True)
        await client.connect()            # gRPC handshake + wallet init
        await client.load_instrument_meta()  # cache market precision
        result = await client.place_limit_order("BTC-USD", "sell", 0.001, 65000, "oid-1")
    """

    def __init__(
        self,
        mnemonic: str,
        address: str,
        subaccount_number: int = 0,
        use_testnet: bool = True,
        timeout: float = 10.0,
    ) -> None:
        self.address = address
        self.subaccount_number = subaccount_number
        self.use_testnet = use_testnet
        self.timeout = timeout

        # Never log this attribute — it is a live Cosmos private key.
        self._mnemonic = mnemonic

        # Populated by connect()
        self._node: Any = None
        self._wallet: Any = None
        self._indexer: Any = None

        # Populated by load_instrument_meta()
        self._instrument_meta: dict[str, InstrumentMeta] = {}
        self._markets: dict[str, Any] = {}  # str -> Market
        self._instrument_meta_ready: asyncio.Event = asyncio.Event()

        # Serializes wallet.sequence increments; concurrent orders corrupt the sequence.
        self._tx_lock: asyncio.Lock = asyncio.Lock()

    def __repr__(self) -> str:
        return (
            f"DydxRESTClient(address={self.address!r}, "
            f"subaccount={self.subaccount_number}, "
            f"testnet={self.use_testnet}, ready={self.is_ready()})"
        )

    # =========================================================================
    # Lifecycle
    # =========================================================================

    def _require_sdk(self) -> None:
        if not _SDK_AVAILABLE:
            raise ImportError(
                "dydx-v4-client is required for dYdX trading. "
                "Add 'dydx-v4-client>=1.1.0' to the Dockerfile pip install block."
            )

    async def connect(self) -> None:
        """
        Initialize NodeClient (gRPC) + Wallet + IndexerClient (REST).
        Must be called once before any trading method.
        """
        self._require_sdk()
        network = TESTNET if self.use_testnet else MAINNET
        self._node = await NodeClient.connect(network.node)
        self._wallet = await Wallet.from_mnemonic(
            self._node, self._mnemonic, self.address
        )
        self._indexer = IndexerClient(network.rest_indexer)
        logger.info(
            "DydxRESTClient connected: address=%s subaccount=%d testnet=%s",
            self.address,
            self.subaccount_number,
            self.use_testnet,
        )

    async def close(self) -> None:
        """Close the gRPC channel."""
        if self._node is not None:
            try:
                await self._node.close()
            except Exception as exc:
                logger.warning("DydxRESTClient.close: %s", exc)
            finally:
                self._node = None

    def normalize_symbol(self, symbol: str) -> str:
        """Convert canonical symbol to dYdX ticker format.

        "BTC-USDT" -> "BTC-USD"
        "BTC-USD"  -> "BTC-USD"  (already correct)
        """
        return symbol.replace("-USDT", "-USD")

    def is_ready(self) -> bool:
        """True if connected and instrument metadata is loaded."""
        return self._node is not None and self._instrument_meta_ready.is_set()

    # =========================================================================
    # Instrument metadata
    # =========================================================================

    async def load_instrument_meta(self) -> int:
        """
        Fetch perpetual market data from the indexer and cache per-symbol
        precision. Must be called once after connect().

        Returns the number of instruments cached. On transient fetch failure
        the prior cache is preserved (empty response -> no change).
        """
        try:
            result = await self._indexer.markets.get_perpetual_markets()
        except Exception as exc:
            logger.warning(
                "load_instrument_meta: indexer fetch failed (%s); keeping prior cache (size=%d)",
                exc,
                len(self._instrument_meta),
            )
            return len(self._instrument_meta)

        markets = result.get("markets", {}) if isinstance(result, dict) else {}
        if not markets:
            logger.warning(
                "load_instrument_meta: empty response; keeping prior cache (size=%d)",
                len(self._instrument_meta),
            )
            return len(self._instrument_meta)

        new_meta: dict[str, InstrumentMeta] = {}
        new_markets: dict[str, Any] = {}

        for ticker, data in markets.items():
            try:
                tick_size = Decimal(str(data.get("tickSize", "1")))
                step_size = Decimal(str(data.get("stepSize", "0.001")))

                new_meta[ticker] = InstrumentMeta(
                    symbol=ticker,
                    quantity_decimals=_decimal_places(step_size),
                    price_decimals=_decimal_places(tick_size),
                    min_quantity=step_size,
                    min_notional_usd=_DEFAULT_MIN_NOTIONAL_USD,
                )
                new_markets[ticker] = Market(data)
            except (ValueError, TypeError, InvalidOperation, Exception) as exc:
                logger.warning("load_instrument_meta: skipping %s: %s", ticker, exc)

        self._instrument_meta = new_meta
        self._markets = new_markets
        self._instrument_meta_ready.set()
        logger.info(
            "load_instrument_meta: cached %d dYdX perpetual markets", len(new_meta)
        )
        return len(new_meta)

    # =========================================================================
    # Quantization and pre-flight validation
    # =========================================================================

    def quantize_order(
        self,
        symbol: str,
        size: "Decimal | float | str",
        price: "Decimal | float | str",
    ) -> tuple[Decimal, Decimal]:
        """
        Quantize size and price to the symbol's exchange-declared precision.

        Raises OrderRejectedError if the metadata cache is not loaded or
        the symbol is unknown.
        """
        if not self._instrument_meta_ready.is_set():
            raise OrderRejectedError(
                code=10001,
                message="instrument metadata not loaded",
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
                raw={
                    "symbol": symbol,
                    "size": str(size),
                    "min_quantity": str(meta.min_quantity),
                },
            )
        if price is not None and price > 0:
            notional = size * price
            if notional < meta.min_notional_usd:
                raise OrderRejectedError(
                    code=10001,
                    message=f"notional {notional} below min_notional {meta.min_notional_usd} for {symbol}",
                    raw={
                        "symbol": symbol,
                        "notional": str(notional),
                        "min_notional": str(meta.min_notional_usd),
                    },
                )

    # =========================================================================
    # Side and clientId helpers
    # =========================================================================

    @staticmethod
    def _to_dydx_side(side: str) -> Any:
        """Map 'buy'/'sell' to dYdX Order.Side.SIDE_BUY / SIDE_SELL."""
        return Order.Side.SIDE_BUY if side.lower() == "buy" else Order.Side.SIDE_SELL

    @staticmethod
    def _oid_to_client_id(client_oid: str) -> int:
        """
        Deterministically map a string client_oid to a dYdX integer clientId.

        dYdX orders use integer clientIds (0..MAX_CLIENT_ID). We derive a
        stable integer from the caller-supplied string so the same string
        always produces the same order for idempotency on retry.
        """
        h = int(hashlib.sha256(client_oid.encode()).hexdigest()[:8], 16)
        return int(h % MAX_CLIENT_ID)

    def _get_market(self, symbol: str) -> Any:
        market = self._markets.get(symbol)
        if market is None:
            raise OrderRejectedError(
                code=10001,
                message=f"symbol {symbol!r} not in market cache",
                raw={"symbol": symbol},
            )
        return market

    # =========================================================================
    # Order placement
    # =========================================================================

    async def place_market_order(
        self,
        symbol: str,
        side: str,
        size: float,
        client_oid: str,
        *,
        reference_price: float | None = None,
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        """
        Place a market order.

        Args:
            symbol: dYdX ticker (e.g. "BTC-USD")
            side: "buy" or "sell"
            size: Order size in base currency
            client_oid: Caller-generated idempotency key (string -> deterministic clientId)
            reference_price: If provided, enforces min-notional pre-flight check
            reduce_only: If True, the order will only reduce an existing position

        Returns:
            Normalized order dict with order_id, side, size, status

        Raises:
            OrderRejectedError: Pre-flight validation failure or chain rejection
            TransientError: Network/gRPC error
        """
        self._require_sdk()
        quantized_size, quantized_ref = self.quantize_order(
            symbol, size, reference_price or 0
        )
        self._validate_min_order(
            symbol,
            quantized_size,
            quantized_ref if reference_price is not None else None,
        )

        market = self._get_market(symbol)
        client_id = self._oid_to_client_id(client_oid)

        async with self._tx_lock:
            try:
                current_block = await self._node.latest_block_height()
                order_id = market.order_id(
                    self.address,
                    self.subaccount_number,
                    client_id,
                    OrderFlags.SHORT_TERM,
                )
                order = market.order(
                    order_id=order_id,
                    order_type=OrderType.MARKET,
                    side=self._to_dydx_side(side),
                    size=float(quantized_size),
                    price=0,
                    time_in_force=Order.TimeInForce.TIME_IN_FORCE_UNSPECIFIED,
                    reduce_only=reduce_only,
                    good_til_block=current_block + _GOOD_TIL_BLOCK_OFFSET,
                )
                tx = await self._node.place_order(wallet=self._wallet, order=order)
                self._wallet.sequence += 1
            except OrderRejectedError:
                raise
            except Exception as exc:
                raise TransientError(f"place_market_order: {exc}") from exc

        _check_tx(tx, client_oid)

        return {
            "order_id": str(client_id),
            "client_oid": client_oid,
            "symbol": symbol,
            "side": side,
            "size": float(quantized_size),
            "price": 0,
            "status": "submitted",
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
        *,
        reduce_only: bool = False,
    ) -> dict[str, Any]:
        """
        Place a limit order.

        Args:
            symbol: dYdX ticker
            side: "buy" or "sell"
            size: Order size in base currency
            price: Limit price
            client_oid: Caller-generated idempotency key
            time_in_force: "GTC", "IOC", or "FOK"
            reduce_only: If True, only reduces an existing position (never opens/increases)

        Returns:
            Normalized order dict

        Raises:
            OrderRejectedError, TransientError
        """
        self._require_sdk()
        quantized_size, quantized_price = self.quantize_order(symbol, size, price)
        self._validate_min_order(symbol, quantized_size, quantized_price)

        market = self._get_market(symbol)
        client_id = self._oid_to_client_id(client_oid)

        _TIF_MAP = {
            "GTC": Order.TimeInForce.TIME_IN_FORCE_UNSPECIFIED,
            "IOC": Order.TimeInForce.TIME_IN_FORCE_IOC,
            "FOK": Order.TimeInForce.TIME_IN_FORCE_IOC,
        }
        dydx_tif = _TIF_MAP.get(
            time_in_force.upper(), Order.TimeInForce.TIME_IN_FORCE_UNSPECIFIED
        )

        async with self._tx_lock:
            try:
                current_block = await self._node.latest_block_height()
                order_id = market.order_id(
                    self.address,
                    self.subaccount_number,
                    client_id,
                    OrderFlags.SHORT_TERM,
                )
                order = market.order(
                    order_id=order_id,
                    order_type=OrderType.LIMIT,
                    side=self._to_dydx_side(side),
                    size=float(quantized_size),
                    price=float(quantized_price),
                    time_in_force=dydx_tif,
                    reduce_only=reduce_only,
                    good_til_block=current_block + _GOOD_TIL_BLOCK_OFFSET,
                )
                tx = await self._node.place_order(wallet=self._wallet, order=order)
                self._wallet.sequence += 1
            except OrderRejectedError:
                raise
            except Exception as exc:
                raise TransientError(f"place_limit_order: {exc}") from exc

        _check_tx(tx, client_oid)

        return {
            "order_id": str(client_id),
            "client_oid": client_oid,
            "symbol": symbol,
            "side": side,
            "size": float(quantized_size),
            "price": float(quantized_price),
            "status": "submitted",
            "commission": 0,
        }

    # =========================================================================
    # Order management
    # =========================================================================

    async def cancel_order(self, order_id: str, symbol: str) -> bool:
        """
        Cancel an open order by its string order_id (which is the clientId).

        Args:
            order_id: String representation of the dYdX integer clientId
            symbol: Ticker (needed to reconstruct the OrderId protobuf)

        Returns:
            True if the cancel transaction was submitted successfully
        """
        self._require_sdk()
        try:
            client_id = int(order_id)
        except (ValueError, TypeError):
            logger.error("cancel_order: cannot parse order_id=%r as int", order_id)
            return False

        market = self._markets.get(symbol)
        if market is None:
            logger.error("cancel_order: symbol %r not in market cache", symbol)
            return False

        async with self._tx_lock:
            try:
                current_block = await self._node.latest_block_height()
                order_id_proto = market.order_id(
                    self.address,
                    self.subaccount_number,
                    client_id,
                    OrderFlags.SHORT_TERM,
                )
                await self._node.cancel_order(
                    wallet=self._wallet,
                    order_id=order_id_proto,
                    good_til_block=current_block + _GOOD_TIL_BLOCK_OFFSET,
                )
                self._wallet.sequence += 1
                return True
            except Exception as exc:
                logger.error(
                    "cancel_order failed for order_id=%s symbol=%s: %s",
                    order_id,
                    symbol,
                    exc,
                )
                return False

    async def get_order_status(self, order_id: str, symbol: str) -> dict[str, Any]:
        """
        Get order status by clientId string.

        Raises TransientError on indexer connectivity failure.
        Returns {"status": "unknown"} if the order is not found.
        """
        try:
            result = await self._indexer.account.get_subaccount_orders(
                self.address, self.subaccount_number, ticker=symbol
            )
        except Exception as exc:
            raise TransientError(f"get_order_status: {exc}") from exc

        orders_list = result if isinstance(result, list) else result.get("orders", [])
        for order in orders_list:
            if str(order.get("clientId")) == order_id:
                return _normalize_order(order)

        return {"order_id": order_id, "status": "unknown", "symbol": symbol}

    async def get_open_orders(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Get all open orders, optionally filtered by symbol."""
        try:
            result = await self._indexer.account.get_subaccount_orders(
                self.address, self.subaccount_number, ticker=symbol, status="OPEN"
            )
        except Exception as exc:
            logger.error("get_open_orders failed: %s", exc)
            return []

        orders_list = result if isinstance(result, list) else result.get("orders", [])
        return [_normalize_order(o) for o in orders_list]

    # =========================================================================
    # Account state
    # =========================================================================

    async def get_positions(self) -> list[dict[str, Any]]:
        """
        Get all open perpetual positions.

        Returns list of dicts with symbol, side ("long"/"short"), size,
        entry_price, unrealized_pnl, cost.
        """
        try:
            result = await self._indexer.account.get_subaccount_perpetual_positions(
                self.address, self.subaccount_number
            )
        except Exception as exc:
            logger.error("get_positions failed: %s", exc)
            return []

        positions_list = (
            result if isinstance(result, list) else result.get("positions", [])
        )
        out = []
        for pos in positions_list:
            if pos.get("status") != "OPEN":
                continue
            size = float(pos.get("size", 0))
            if size == 0:
                continue
            out.append(
                {
                    "symbol": pos.get("market"),
                    "side": "long" if pos.get("side") == "LONG" else "short",
                    "size": abs(size),
                    "entry_price": float(pos.get("entryPrice", 0)),
                    "unrealized_pnl": float(pos.get("unrealizedPnl", 0)),
                    "cost": abs(size) * float(pos.get("entryPrice", 0)),
                }
            )
        return out

    async def get_account_equity(self) -> float:
        """Return total subaccount equity in USDC."""
        try:
            result = await self._indexer.account.get_subaccount(
                self.address, self.subaccount_number
            )
        except Exception as exc:
            logger.error("get_account_equity failed: %s", exc)
            return 0.0

        subaccount = (
            result.get("subaccount", result) if isinstance(result, dict) else result
        )
        return float(subaccount.get("equity", 0))

    def get_status(self) -> dict[str, Any]:
        """Return client connection status dict."""
        return {
            "connected": self._node is not None,
            "address": self.address,
            "subaccount_number": self.subaccount_number,
            "use_testnet": self.use_testnet,
            "instrument_count": len(self._instrument_meta),
            "sdk_available": _SDK_AVAILABLE,
        }


# =============================================================================
# Private helpers
# =============================================================================


def _decimal_places(d: Decimal) -> int:
    """Return the number of decimal places in a Decimal (e.g. Decimal('0.001') -> 3)."""
    s = str(d)
    return len(s.split(".")[-1]) if "." in s else 0


def _check_tx(tx: Any, client_oid: str) -> None:
    """Raise OrderRejectedError if the transaction response signals failure."""
    if not isinstance(tx, dict):
        return
    tx_resp = tx.get("tx_response", tx)
    if not isinstance(tx_resp, dict):
        return
    code = tx_resp.get("code", 0)
    if code != 0:
        raw_log = tx_resp.get("raw_log", "")
        raise OrderRejectedError(
            code=code,
            message=f"dYdX tx rejected (client_oid={client_oid}): {raw_log}",
            raw=tx_resp,
        )


_ORDER_STATUS_MAP = {
    "OPEN": "open",
    "FILLED": "filled",
    "CANCELED": "cancelled",
    "BEST_EFFORT_OPENED": "open",
    "BEST_EFFORT_CANCELED": "cancelled",
    "UNTRIGGERED": "pending",
}


def _normalize_order(order: dict[str, Any]) -> dict[str, Any]:
    """Normalize a dYdX indexer order dict to the common format."""
    return {
        "order_id": str(order.get("clientId")),
        "symbol": order.get("ticker"),
        "side": (order.get("side") or "").lower(),
        "type": (order.get("type") or "").lower(),
        "size": float(order.get("size", 0)),
        "price": float(order.get("price", 0)) if order.get("price") else None,
        "filled_size": float(order.get("totalFilled", 0)),
        "avg_price": float(order.get("avgPrice", 0)) if order.get("avgPrice") else 0,
        "status": _ORDER_STATUS_MAP.get(order.get("status", ""), "unknown"),
        "commission": 0,
        "created_at": order.get("createdAtHeight"),
        "updated_at": order.get("updatedAt"),
    }


# =============================================================================
# Factory
# =============================================================================


def create_dydx_client(
    mnemonic: str | None = None,
    address: str | None = None,
    subaccount_number: int | None = None,
    use_testnet: bool | None = None,
) -> DydxRESTClient:
    """
    Create a DydxRESTClient from provided args or env vars.

    Env vars (used as fallback when args are None):
        DYDX_MNEMONIC, DYDX_ADDRESS, DYDX_SUBACCOUNT_NUMBER, DYDX_USE_TESTNET

    Note: Does NOT call connect() or load_instrument_meta(). Caller must do so.
    """
    import os

    mn = mnemonic or os.environ.get("DYDX_MNEMONIC", "").strip()
    addr = address or os.environ.get("DYDX_ADDRESS", "").strip()
    sub = (
        subaccount_number
        if subaccount_number is not None
        else int(os.environ.get("DYDX_SUBACCOUNT_NUMBER", "0"))
    )
    testnet = (
        use_testnet
        if use_testnet is not None
        else os.environ.get("DYDX_USE_TESTNET", "true").lower() in ("1", "true", "yes")
    )

    if not mn or not addr:
        logger.warning(
            "create_dydx_client: DYDX_MNEMONIC and/or DYDX_ADDRESS not set. "
            "Client will not be able to connect."
        )

    return DydxRESTClient(
        mnemonic=mn,
        address=addr,
        subaccount_number=sub,
        use_testnet=testnet,
    )
