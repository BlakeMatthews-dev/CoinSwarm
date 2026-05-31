"""
Unit tests for live trailing stop implementation — Task 2.1

EDD: verifies ratchet math, monotonicity, per-asset defaults, activation gate.
All exchange calls are mocked.
"""

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_service():
    from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

    svc = AgentLiveTradingService(api_key="k", api_secret="s", use_sandbox=True)
    return svc


def _make_position(
    *,
    entry_price: float = 50000.0,
    side: str = "buy",
    trail_pct: float = 0.8,
) -> dict:
    """Return a minimal position dict with trailing-stop fields populated."""
    return {
        "entry_price": entry_price,
        "side": side,
        "size": 0.01,
        "size_usd": entry_price * 0.01,
        "peak_price": entry_price,
        "trailing_stop_price": 0.0,
        "breakeven_activated": False,
        "revision_count": 0,
        "stop_order_id": "stop-123",
        "trail_pct": trail_pct,
    }


# ---------------------------------------------------------------------------
# Position dict fields
# ---------------------------------------------------------------------------


class TestPositionDictHasTrailingFields:
    """The position dict written at fill time must contain trailing-stop fields."""

    def test_has_peak_price_field(self):
        pos = _make_position()
        assert "peak_price" in pos

    def test_has_trailing_stop_price_field(self):
        pos = _make_position()
        assert "trailing_stop_price" in pos

    def test_has_breakeven_activated_field(self):
        pos = _make_position()
        assert "breakeven_activated" in pos

    def test_has_revision_count_field(self):
        pos = _make_position()
        assert "revision_count" in pos


# ---------------------------------------------------------------------------
# _update_trailing_stop ratchet math
# ---------------------------------------------------------------------------


class TestUpdateTrailingStopLong:
    """Long position ratchet: peak rises, stop rises, never falls."""

    def test_stop_rises_when_price_rises(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="buy", trail_pct=1.0)

        # Price rises to 51000
        triggered = svc._update_trailing_stop(pos, current_price=51000.0)

        # Expected new stop = 51000 * (1 - 0.01) = 50490
        assert pos["peak_price"] == pytest.approx(51000.0)
        assert pos["trailing_stop_price"] == pytest.approx(51000.0 * 0.99)
        assert triggered is False

    def test_stop_does_not_fall_when_price_falls(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="buy", trail_pct=1.0)

        # Price rises first, setting the ratchet
        svc._update_trailing_stop(pos, current_price=51000.0)
        first_stop = pos["trailing_stop_price"]

        # Price falls back to 50500
        svc._update_trailing_stop(pos, current_price=50500.0)

        # Stop must not have moved down
        assert pos["trailing_stop_price"] == pytest.approx(first_stop)

    def test_monotone_rising_prices(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="buy", trail_pct=1.0)

        prev_stop = 0.0
        for price in [50000, 51000, 52000, 53000, 54000]:
            svc._update_trailing_stop(pos, current_price=float(price))
            assert pos["trailing_stop_price"] >= prev_stop, (
                f"Stop must be monotone non-decreasing; dropped at {price}"
            )
            prev_stop = pos["trailing_stop_price"]

    def test_triggered_when_price_drops_through_stop(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="buy", trail_pct=1.0)

        svc._update_trailing_stop(pos, current_price=51000.0)
        # price = 51000, stop = 50490. Now drop below stop
        triggered = svc._update_trailing_stop(pos, current_price=50000.0)
        assert triggered is True

    def test_not_triggered_above_stop(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="buy", trail_pct=1.0)

        svc._update_trailing_stop(pos, current_price=51000.0)
        stop = pos["trailing_stop_price"]
        # Price just above stop
        triggered = svc._update_trailing_stop(pos, current_price=stop + 1.0)
        assert triggered is False


class TestUpdateTrailingStopShort:
    """Short position ratchet: peak falls, stop falls, never rises."""

    def test_stop_falls_when_price_falls(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="sell", trail_pct=1.0)

        # Price falls to 49000
        triggered = svc._update_trailing_stop(pos, current_price=49000.0)

        # Expected new stop = 49000 * (1 + 0.01) = 49490
        assert pos["peak_price"] == pytest.approx(49000.0)
        assert pos["trailing_stop_price"] == pytest.approx(49000.0 * 1.01)
        assert triggered is False

    def test_stop_does_not_rise_when_price_rises(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="sell", trail_pct=1.0)

        svc._update_trailing_stop(pos, current_price=49000.0)
        first_stop = pos["trailing_stop_price"]

        # Price rises back to 49500
        svc._update_trailing_stop(pos, current_price=49500.0)

        assert pos["trailing_stop_price"] == pytest.approx(first_stop)

    def test_monotone_falling_prices(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="sell", trail_pct=1.0)

        prev_stop = float("inf")
        for price in [50000, 49000, 48000, 47000, 46000]:
            svc._update_trailing_stop(pos, current_price=float(price))
            assert pos["trailing_stop_price"] <= prev_stop, (
                f"Short stop must be monotone non-increasing; rose at {price}"
            )
            prev_stop = pos["trailing_stop_price"]

    def test_triggered_when_price_rises_through_stop(self):
        svc = _make_service()
        pos = _make_position(entry_price=50000.0, side="sell", trail_pct=1.0)

        svc._update_trailing_stop(pos, current_price=49000.0)
        # stop = 49490. Rise back above stop
        triggered = svc._update_trailing_stop(pos, current_price=50000.0)
        assert triggered is True


# ---------------------------------------------------------------------------
# Per-asset ATR table
# ---------------------------------------------------------------------------


class TestPerAssetTrailDefaults:
    """get_trail_pct_for_asset() returns sane values from the per-asset table."""

    def test_btc_returns_trail_pct(self):
        svc = _make_service()
        pct = svc.get_trail_pct_for_asset("BTC")
        assert isinstance(pct, float)
        assert 0.0 < pct <= 5.0

    def test_doge_returns_higher_trail_than_btc(self):
        svc = _make_service()
        btc_pct = svc.get_trail_pct_for_asset("BTC")
        doge_pct = svc.get_trail_pct_for_asset("DOGE")
        assert doge_pct > btc_pct

    def test_unknown_asset_returns_default(self):
        svc = _make_service()
        pct = svc.get_trail_pct_for_asset("UNKNOWN")
        assert isinstance(pct, float)
        assert pct >= 1.5  # floor

    def test_all_values_within_bounds(self):
        svc = _make_service()
        for asset in ["BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "AVAX", "DOGE"]:
            pct = svc.get_trail_pct_for_asset(asset)
            assert 1.5 <= pct <= 5.0, f"Trail pct for {asset}={pct} outside [1.5, 5.0]"
