"""
DATA-1 unit tests: quote freshness and cross-exchange spread gates.

All tests use time.monotonic() anchors so they don't depend on wall-clock state.
"""

import time

import pytest

from Fast_Swarm.Trading.data_freshness import (
    MAX_CROSS_EXCHANGE_SPREAD_PCT,
    MAX_QUOTE_AGE_SECONDS,
    RECONNECT_WARMUP_SECONDS,
    validate_cross_exchange_spread,
    validate_quote_freshness,
)

# =============================================================================
# TestValidateQuoteFreshness
# =============================================================================


class TestValidateQuoteFreshness:
    """Tests for validate_quote_freshness."""

    def test_fresh_quote_passes(self):
        """A quote received 1 second ago passes the age gate."""
        last = time.monotonic() - 1.0
        ok, msg = validate_quote_freshness("BTC-USDT", last)
        assert ok
        assert msg == ""

    def test_stale_quote_fails(self):
        """A quote older than MAX_QUOTE_AGE_SECONDS is rejected."""
        last = time.monotonic() - (MAX_QUOTE_AGE_SECONDS + 1.0)
        ok, msg = validate_quote_freshness("BTC-USDT", last)
        assert not ok
        assert "[DATA-1]" in msg
        assert "Stale quote" in msg
        assert "BTC-USDT" in msg

    def test_no_quote_yet_fails(self):
        """None (no quote ever received) is rejected."""
        ok, msg = validate_quote_freshness("ETH-USDT", None)
        assert not ok
        assert "[DATA-1]" in msg
        assert "No quote received" in msg

    def test_reconnect_warmup_blocks(self):
        """freshness_blocked_until in the future blocks even a fresh quote."""
        last = time.monotonic() - 0.1  # very fresh
        blocked_until = time.monotonic() + 5.0
        ok, msg = validate_quote_freshness("SOL-USDT", last, blocked_until)
        assert not ok
        assert "Reconnect warmup" in msg
        assert "SOL-USDT" in msg

    def test_expired_warmup_allows_fresh_quote(self):
        """A warmup that has already expired does not block a fresh quote."""
        last = time.monotonic() - 0.1
        blocked_until = time.monotonic() - 1.0  # already expired
        ok, msg = validate_quote_freshness("BTC-USDT", last, blocked_until)
        assert ok
        assert msg == ""

    def test_custom_max_age(self):
        """max_age_seconds override is respected."""
        last = time.monotonic() - 3.0
        # With default 5s max, this should pass
        ok_default, _ = validate_quote_freshness("BTC-USDT", last)
        assert ok_default
        # With a 2s max, it should fail
        ok_tight, msg_tight = validate_quote_freshness("BTC-USDT", last, max_age_seconds=2.0)
        assert not ok_tight
        assert "Stale quote" in msg_tight

    def test_warmup_blocks_before_age_check(self):
        """Warmup gate fires even when last_quote_at is None."""
        blocked_until = time.monotonic() + 3.0
        ok, msg = validate_quote_freshness("AVAX-USDT", None, blocked_until)
        assert not ok
        assert "Reconnect warmup" in msg  # warmup wins over "no quote"


# =============================================================================
# TestValidateCrossExchangeSpread
# =============================================================================


class TestValidateCrossExchangeSpread:
    """Tests for validate_cross_exchange_spread."""

    def test_tight_spread_passes(self):
        """Prices within 0.5% spread pass the gate."""
        prices = {"binance": 50000.0, "coinbase": 50200.0}  # 0.4% spread
        ok, msg = validate_cross_exchange_spread("BTC-USDT", prices)
        assert ok
        assert msg == ""

    def test_wide_spread_fails(self):
        """Prices with > MAX_CROSS_EXCHANGE_SPREAD_PCT spread are rejected."""
        prices = {"binance": 50000.0, "coinbase": 50700.0}  # 1.4% spread
        ok, msg = validate_cross_exchange_spread("BTC-USDT", prices)
        assert not ok
        assert "[DATA-1]" in msg
        assert "Cross-exchange spread" in msg
        assert "BTC-USDT" in msg

    def test_single_exchange_passes(self):
        """Only one exchange available — no comparison possible, pass."""
        prices = {"binance": 50000.0}
        ok, msg = validate_cross_exchange_spread("BTC-USDT", prices)
        assert ok

    def test_empty_prices_passes(self):
        """No exchange data — no comparison possible, pass."""
        ok, msg = validate_cross_exchange_spread("BTC-USDT", {})
        assert ok

    def test_zero_prices_excluded(self):
        """Zero-price entries (missing data) are excluded from comparison."""
        # Only one valid price after filtering zeros
        prices = {"binance": 50000.0, "coinbase": 0.0, "dydx": 0.0}
        ok, msg = validate_cross_exchange_spread("BTC-USDT", prices)
        assert ok  # only one valid price, no spread to measure

    def test_negative_price_excluded(self):
        """Negative prices are excluded (same guard as zero)."""
        prices = {"binance": 50000.0, "coinbase": -1.0}
        ok, msg = validate_cross_exchange_spread("BTC-USDT", prices)
        assert ok

    def test_custom_max_spread(self):
        """max_spread_pct override is respected."""
        prices = {"binance": 50000.0, "coinbase": 50050.0}  # 0.1% spread
        # With default 1%, this passes
        ok_default, _ = validate_cross_exchange_spread("BTC-USDT", prices)
        assert ok_default
        # With 0.05% max, it fails
        ok_tight, msg_tight = validate_cross_exchange_spread("BTC-USDT", prices, max_spread_pct=0.0005)
        assert not ok_tight
        assert "Cross-exchange spread" in msg_tight

    def test_spread_at_exact_limit_passes(self):
        """Spread exactly at the limit is accepted (strict >)."""
        spread_fraction = MAX_CROSS_EXCHANGE_SPREAD_PCT
        prices = {"binance": 1000.0, "coinbase": 1000.0 * (1 + spread_fraction)}
        ok, _ = validate_cross_exchange_spread("BTC-USDT", prices)
        assert ok  # equal to limit => not strictly greater

    def test_spread_just_above_limit_fails(self):
        """Spread one tick above the limit is rejected."""
        spread_fraction = MAX_CROSS_EXCHANGE_SPREAD_PCT + 0.001
        prices = {"binance": 1000.0, "coinbase": 1000.0 * (1 + spread_fraction)}
        ok, _ = validate_cross_exchange_spread("BTC-USDT", prices)
        assert not ok

    def test_three_exchanges_uses_min_and_max(self):
        """With 3 exchanges, spread is between min and max price."""
        prices = {
            "binance": 50000.0,
            "coinbase": 50200.0,  # 0.4% above low
            "dydx": 50600.0,      # 1.2% above low — fails
        }
        ok, msg = validate_cross_exchange_spread("BTC-USDT", prices)
        assert not ok
        assert "Cross-exchange spread" in msg
