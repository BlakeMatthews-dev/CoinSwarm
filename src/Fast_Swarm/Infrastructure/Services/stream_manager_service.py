import asyncio
import logging
import time

from Fast_Swarm.exchanges.base_ws import (
    BaseWebSocketClient,
    BookTickerData,
    KlineData,
    NormalizedOrderBook,
    NormalizedTrade,
)
from Fast_Swarm.exchanges.binance_ws import BinanceWebSocket
from Fast_Swarm.exchanges.coinbase_ws import CoinbaseWebSocket
from Fast_Swarm.exchanges.dydx_ws import DydxWebSocket
from Fast_Swarm.exchanges.hyperliquid_ws import HyperliquidWebSocket

logger = logging.getLogger(__name__)


class StreamManagerService:
    """
    Unified WebSocket Stream Manager Service.
    Handles multiple exchange connections and dispatches data to collectors.
    All exchanges feed data simultaneously (tandem, not failover).
    """

    def __init__(self):
        self.clients: dict[str, BaseWebSocketClient] = {
            "binance": BinanceWebSocket(),
            "coinbase": CoinbaseWebSocket(),
            "hyperliquid": HyperliquidWebSocket(),
            "dydx": DydxWebSocket(),
        }
        self._running = False
        self._tasks: list[asyncio.Task] = []
        self._callbacks = {
            "trade": [],
            "kline": [],
            "ticker": [],
            "order_book": [],
        }
        # DATA-1: last tick time per symbol (time.monotonic()); populated by _handle_ticker
        self.last_quote_at: dict[str, float] = {}
        # DATA-1: per-symbol cross-exchange mid-prices for spread anomaly detection
        self._cross_exchange_prices: dict[str, dict[str, float]] = {}

    def on_trade(self, callback):
        self._callbacks["trade"].append(callback)

    def on_kline(self, callback):
        self._callbacks["kline"].append(callback)

    def on_ticker(self, callback):
        self._callbacks["ticker"].append(callback)

    def on_order_book(self, callback):
        self._callbacks["order_book"].append(callback)

    async def start(self, symbols: dict[str, list[str]]):
        """
        Start all exchange streams.
        symbols: {'binance': ['BTCUSDT'], 'coinbase': ['BTC-USD']}
        """
        self._running = True
        logger.info("Starting StreamManagerService...")

        # Setup callbacks for each client
        for name, client in self.clients.items():
            client.on_trade(self._handle_trade)
            client.on_kline(self._handle_kline)
            client.on_book_ticker(self._handle_ticker)
            client.on_order_book(self._handle_order_book)

            # Subscribe to requested symbols
            if name in symbols:
                await client.subscribe_trades(symbols[name])
                # Only subscribe to klines if the client supports it
                if hasattr(client, "subscribe_klines"):
                    await client.subscribe_klines(symbols[name])
                await client.subscribe_order_book(symbols[name])
                # Book ticker for spread tracking and freshness gate
                if hasattr(client, "subscribe_book_ticker"):
                    await client.subscribe_book_ticker(symbols[name])

            # Run connection in background task
            task = asyncio.create_task(client.connect())
            self._tasks.append(task)

    async def stop(self):
        """Gracefully stop all streams."""
        self._running = False
        for name, client in self.clients.items():
            try:
                await client.disconnect()
            except Exception:
                pass

        for task in self._tasks:
            task.cancel()

        # Wait for cancelled tasks to finish (prevents WinError 10038 on Windows
        # where select() fails on already-closed sockets during event loop teardown)
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)

        self._tasks.clear()
        logger.info("StreamManagerService stopped.")

    def _handle_trade(self, trade: NormalizedTrade):
        for cb in self._callbacks["trade"]:
            cb(trade)

    def _handle_kline(self, kline: KlineData):
        for cb in self._callbacks["kline"]:
            cb(kline)

    def _handle_ticker(self, ticker: BookTickerData):
        # DATA-1: stamp last tick time and update cross-exchange price map
        self.last_quote_at[ticker.symbol] = time.monotonic()
        mid = (ticker.best_bid + ticker.best_ask) / 2 if ticker.best_ask > 0 else 0.0
        if mid > 0:
            self._cross_exchange_prices.setdefault(ticker.symbol, {})[ticker.exchange] = mid
        for cb in self._callbacks["ticker"]:
            cb(ticker)

    def _handle_order_book(self, order_book: NormalizedOrderBook):
        for cb in self._callbacks["order_book"]:
            cb(order_book)

    def get_status(self) -> dict:
        return {name: client.get_status() for name, client in self.clients.items()}

    # =========================================================================
    # DATA-1: Quote freshness accessors
    # =========================================================================

    def get_last_quote_at(self, symbol: str) -> float | None:
        """Return time.monotonic() stamp of the last ticker for symbol, or None."""
        return self.last_quote_at.get(symbol)

    def get_freshness_blocked_until(self) -> float:
        """Return the latest freshness_blocked_until across all WS clients.

        A single exchange reconnect blocks all live orders until its warmup
        expires — better to miss one cycle than to trade on stale replayed data.
        """
        return max((c.freshness_blocked_until for c in self.clients.values()), default=0.0)

    def get_cross_exchange_prices(self, symbol: str) -> dict[str, float]:
        """Return a copy of the latest mid-prices by exchange for symbol."""
        return dict(self._cross_exchange_prices.get(symbol, {}))
