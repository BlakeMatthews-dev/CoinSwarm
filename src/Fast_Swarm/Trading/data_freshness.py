"""
DATA-1: Quote freshness gates for live trading.

Three guards that must pass before a live order is placed:
  1. Reconnect warmup  -- block for RECONNECT_WARMUP_SECONDS after any WS reconnect
  2. Quote age         -- last tick must be < MAX_QUOTE_AGE_SECONDS old
  3. Cross-exchange spread -- reject if spread between exchange mid-prices is anomalous

All timestamps use time.monotonic() so they are immune to NTP clock adjustments.
"""

import time

MAX_QUOTE_AGE_SECONDS: float = 5.0
RECONNECT_WARMUP_SECONDS: float = 10.0
MAX_CROSS_EXCHANGE_SPREAD_PCT: float = 0.01  # 1%
QUOTE_HEARTBEAT_ALARM_SECONDS: float = 60.0  # page if any tracked symbol is silent this long

ORDER_REJECTED_CODE_STALE_QUOTE: int = 99002


def validate_quote_freshness(
    symbol: str,
    last_quote_at: float | None,
    freshness_blocked_until: float = 0.0,
    *,
    max_age_seconds: float = MAX_QUOTE_AGE_SECONDS,
) -> tuple[bool, str]:
    """
    Returns (is_fresh, error_message).

    Reconnect warmup is checked before quote age: during warmup the exchange
    may be replaying stale messages so age alone is not a reliable signal.

    Args:
        symbol: Symbol being traded (for error messages only).
        last_quote_at: time.monotonic() stamp of the last tick received, or None.
        freshness_blocked_until: time.monotonic() deadline until which trading is
            blocked for reconnect warmup. 0.0 means no warmup in effect.
        max_age_seconds: Maximum acceptable quote age in seconds.
    """
    now = time.monotonic()

    if freshness_blocked_until > 0 and now < freshness_blocked_until:
        remaining = freshness_blocked_until - now
        return False, f"[DATA-1] Reconnect warmup active: {remaining:.1f}s remaining for {symbol}"

    if last_quote_at is None:
        return False, f"[DATA-1] No quote received yet for {symbol}"

    age = now - last_quote_at
    if age > max_age_seconds:
        return False, f"[DATA-1] Stale quote for {symbol}: {age:.1f}s old (max {max_age_seconds:.0f}s)"

    return True, ""


def validate_cross_exchange_spread(
    symbol: str,
    prices: dict[str, float],
    max_spread_pct: float = MAX_CROSS_EXCHANGE_SPREAD_PCT,
) -> tuple[bool, str]:
    """
    Returns (is_within_tolerance, error_message).

    Requires at least 2 exchanges with positive prices to make a comparison.
    If only one exchange has data, returns (True, "") — no spread to check.

    Args:
        symbol: Symbol being traded (for error messages only).
        prices: Mapping of exchange name -> mid-price.  Zero / negative values
            are treated as missing and excluded from the comparison.
        max_spread_pct: Fraction (not percent) of low price allowed as spread.
    """
    valid = {ex: p for ex, p in prices.items() if isinstance(p, (int, float)) and p > 0}
    if len(valid) < 2:
        return True, ""

    low = min(valid.values())
    high = max(valid.values())
    spread_pct = (high - low) / low

    if spread_pct > max_spread_pct:
        return False, (
            f"[DATA-1] Cross-exchange spread for {symbol}: "
            f"{spread_pct * 100:.3f}% exceeds {max_spread_pct * 100:.1f}% limit -- {valid}"
        )

    return True, ""
