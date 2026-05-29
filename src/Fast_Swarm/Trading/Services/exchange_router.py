"""
Exchange router — selects the right venue adapter for each order.

Phase B: always returns the single configured default client (no-op).
Phase C: routes shorts on whitelisted symbols to dYdX when DYDX_TRADING_ENABLED.

Future phases will add Hyperliquid, Binance.US, and funding-rate aware routing.
"""

from Fast_Swarm.exchanges.base_client import ExchangeClient

# Conservative initial whitelist — only deep-liquid perp pairs.
# Alt-perp depth on dYdX varies and can blow out slippage budgets.
_DEFAULT_DYDX_SYMBOLS: frozenset[str] = frozenset({"BTC-USDT", "ETH-USDT"})


class ExchangeRouter:
    def __init__(
        self,
        default_client: ExchangeClient,
        *,
        dydx_client: ExchangeClient | None = None,
        dydx_enabled: bool = False,
        dydx_symbols: frozenset[str] = _DEFAULT_DYDX_SYMBOLS,
    ) -> None:
        self._default = default_client
        self._dydx_client = dydx_client
        self._dydx_enabled = dydx_enabled
        self._dydx_symbols = dydx_symbols

    def client_for(self, symbol: str, side: str, action: str) -> ExchangeClient:
        """Return the venue adapter to use for this order.

        Phase C routing policy:
            side == short/sell  AND  DYDX_TRADING_ENABLED  AND  symbol in whitelist
              -> DydxRESTClient
            everything else -> default (CryptoComRESTClient)

        Args:
            symbol: Canonical symbol (e.g. "BTC-USDT")
            side:   "buy"/"long" or "sell"/"short"
            action: "open" or "close"

        Returns:
            The exchange adapter that should execute this order.
        """
        is_short = side.lower() in ("sell", "short")
        if (
            self._dydx_enabled
            and self._dydx_client is not None
            and is_short
            and symbol in self._dydx_symbols
        ):
            return self._dydx_client
        return self._default
