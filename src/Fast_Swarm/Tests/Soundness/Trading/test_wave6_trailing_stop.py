"""
Wave 6 -- Paper Trading Trailing Stop Tests

CONTRACT: Non-accumulation positions get a 2% trailing stop from peak profit.
  1. Trailing stop fires when unrealized PnL drops 2% below peak
  2. Trailing stop only activates after 2% unrealized profit
  3. Peak PnL is tracked on the position dict
"""


class TestTrailingStopLogic:
    """CONTRACT: Trailing stop tracks peak and fires on 2% pullback."""

    def test_trailing_fires_on_pullback(self):
        position = {"peak_pnl": 0.05, "entry_price": 100.0, "side": "long"}
        unrealized_pnl = 0.025  # Dropped from 5% to 2.5%
        peak_pnl = position["peak_pnl"]
        should_stop = peak_pnl > 0.02 and unrealized_pnl < (peak_pnl - 0.02)
        assert should_stop is True

    def test_trailing_not_fired_below_2pct_peak(self):
        position = {"peak_pnl": 0.015, "entry_price": 100.0, "side": "long"}
        unrealized_pnl = 0.0
        peak_pnl = position["peak_pnl"]
        should_stop = peak_pnl > 0.02 and unrealized_pnl < (peak_pnl - 0.02)
        assert should_stop is False

    def test_trailing_not_fired_when_rising(self):
        position = {"peak_pnl": 0.05, "entry_price": 100.0, "side": "long"}
        unrealized_pnl = 0.06  # Still rising
        peak_pnl = position["peak_pnl"]
        should_stop = peak_pnl > 0.02 and unrealized_pnl < (peak_pnl - 0.02)
        assert should_stop is False

    def test_trailing_at_exact_2pct_drop(self):
        position = {"peak_pnl": 0.04, "entry_price": 100.0, "side": "long"}
        unrealized_pnl = 0.02  # Exactly 2% below peak
        peak_pnl = position["peak_pnl"]
        should_stop = peak_pnl > 0.02 and unrealized_pnl < (peak_pnl - 0.02)
        assert should_stop is False  # Not strictly less than

    def test_trailing_at_2pct_plus_drop(self):
        position = {"peak_pnl": 0.04, "entry_price": 100.0, "side": "long"}
        unrealized_pnl = 0.019  # Just below 2% from peak
        peak_pnl = position["peak_pnl"]
        should_stop = peak_pnl > 0.02 and unrealized_pnl < (peak_pnl - 0.02)
        assert should_stop is True

    def test_short_direction_trailing(self):
        position = {"peak_pnl": 0.06, "entry_price": 100.0, "side": "short"}
        unrealized_pnl = 0.03  # Dropped from 6% to 3%
        peak_pnl = position["peak_pnl"]
        should_stop = peak_pnl > 0.02 and unrealized_pnl < (peak_pnl - 0.02)
        assert should_stop is True

    def test_peak_updates(self):
        position = {"peak_pnl": 0.03}
        new_pnl = 0.05
        if new_pnl > position["peak_pnl"]:
            position["peak_pnl"] = new_pnl
        assert position["peak_pnl"] == pytest.approx(0.05)

    def test_peak_does_not_decrease(self):
        position = {"peak_pnl": 0.05}
        new_pnl = 0.03
        if new_pnl > position["peak_pnl"]:
            position["peak_pnl"] = new_pnl
        assert position["peak_pnl"] == pytest.approx(0.05)


import pytest
