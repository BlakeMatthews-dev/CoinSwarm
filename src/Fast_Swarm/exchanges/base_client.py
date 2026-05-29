"""
Exchange client Protocol — the minimal interface all venue adapters must implement.

Every exchange adapter (CryptoComRESTClient, DydxRESTClient, HyperliquidRESTClient,
BinanceUSRESTClient, ...) must structurally conform to this Protocol so that
ExchangeRouter can hand off orders without knowing which venue it is talking to.

reduce_only=True is required on close orders for perpetuals (dYdX, Hyperliquid).
Spot-only adapters (Crypto.com) accept the parameter and silently ignore it.
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ExchangeClient(Protocol):
    async def close(self) -> None: ...

    def normalize_symbol(self, symbol: str) -> str: ...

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
    ) -> dict[str, Any]: ...

    async def place_market_order(
        self,
        symbol: str,
        side: str,
        size: float,
        client_oid: str,
        *,
        reduce_only: bool = False,
    ) -> dict[str, Any]: ...

    async def cancel_order(self, order_id: str, symbol: str) -> bool: ...

    async def get_order_status(
        self, order_id: str, symbol: str
    ) -> dict[str, Any] | None: ...
