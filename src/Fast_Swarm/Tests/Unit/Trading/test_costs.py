"""
Unit tests for Fast_Swarm.Trading.costs (RISK-7).

Validates the CostModel fee/slippage maths and the CRYPTO_COM singleton
values that all trading paths reference.
"""

import pytest

from Fast_Swarm.Trading.costs import CRYPTO_COM, CostModel

# =============================================================================
# CostModel construction
# =============================================================================


class TestCostModelConstruction:
    def test_default_taker_fee(self):
        cm = CostModel()
        assert cm.taker_fee_pct == pytest.approx(0.00075)

    def test_default_maker_fee(self):
        cm = CostModel()
        assert cm.maker_fee_pct == pytest.approx(0.00040)

    def test_crypto_com_factory_equals_default(self):
        assert CostModel.from_crypto_com().taker_fee_pct == CostModel().taker_fee_pct

    def test_slippage_tiers_present(self):
        cm = CostModel()
        for tier in ("tier1", "tier2", "tier3", "tier4"):
            assert tier in cm.slippage_bps_per_tier

    def test_slippage_tier_ordering(self):
        """Higher tier = higher slippage."""
        cm = CostModel()
        assert (
            cm.slippage_bps_per_tier["tier1"]
            < cm.slippage_bps_per_tier["tier2"]
            < cm.slippage_bps_per_tier["tier3"]
            < cm.slippage_bps_per_tier["tier4"]
        )


# =============================================================================
# fee_pct
# =============================================================================


class TestFeePct:
    def test_taker_default(self):
        assert CRYPTO_COM.fee_pct() == pytest.approx(0.00075)

    def test_taker_explicit(self):
        assert CRYPTO_COM.fee_pct(order_type="taker") == pytest.approx(0.00075)

    def test_maker(self):
        assert CRYPTO_COM.fee_pct(order_type="maker") == pytest.approx(0.00040)

    def test_maker_cheaper_than_taker(self):
        assert CRYPTO_COM.fee_pct(order_type="maker") < CRYPTO_COM.fee_pct(order_type="taker")


# =============================================================================
# assumed_fee_usd
# =============================================================================


class TestAssumedFeeUsd:
    def test_zero_notional(self):
        assert CRYPTO_COM.assumed_fee_usd(0) == pytest.approx(0)

    def test_taker_fee_on_10k(self):
        # 0.075% of 10,000 = 7.50
        assert CRYPTO_COM.assumed_fee_usd(10_000) == pytest.approx(7.50)

    def test_maker_fee_on_10k(self):
        # 0.040% of 10,000 = 4.00
        assert CRYPTO_COM.assumed_fee_usd(10_000, order_type="maker") == pytest.approx(4.00)


# =============================================================================
# assumed_round_trip_pct  (decimal fraction, NOT percentage)
# =============================================================================


class TestAssumedRoundTripPct:
    def test_btc_round_trip_is_decimal_fraction(self):
        pct = CRYPTO_COM.assumed_round_trip_pct("BTC")
        # 1 bps slip + 2 bps spread + 7.5 bps fee per side, * 2 sides
        # = (0.0001 + 0.0002 + 0.00075) * 2 = 0.0021
        assert pct == pytest.approx(0.0021)

    def test_eth_same_tier_as_btc(self):
        assert CRYPTO_COM.assumed_round_trip_pct("ETH") == pytest.approx(CRYPTO_COM.assumed_round_trip_pct("BTC"))

    def test_tier4_higher_than_tier1(self):
        btc = CRYPTO_COM.assumed_round_trip_pct("BTC")
        unknown = CRYPTO_COM.assumed_round_trip_pct("SHIB")
        assert unknown > btc

    def test_positive_for_all_tiers(self):
        for sym in ("BTC", "SOL", "DOT", "SHIB"):
            assert CRYPTO_COM.assumed_round_trip_pct(sym) > 0

    def test_round_trip_includes_both_sides(self):
        """Round-trip should be > single-side fee alone."""
        single_side = CRYPTO_COM.taker_fee_pct
        assert CRYPTO_COM.assumed_round_trip_pct("BTC") > single_side


# =============================================================================
# Backtest unit compatibility (RISK-7 bug guard)
# =============================================================================


class TestBacktestCostUnits:
    """Ensure get_trading_costs_breakdown returns percentage-point units.

    _close_trade computes gross_pnl = (exit - entry) / entry * 100
    and subtracts fees_pct and slippage_pct from it.  Those values must
    be in the same percentage-point unit, not decimal fractions.
    """

    def test_tier1_fee_is_percentage_not_fraction(self):
        from Fast_Swarm.Backtest.Services.backtest_service import get_trading_costs_breakdown

        bd = get_trading_costs_breakdown("BTC")
        # 0.075% per side * 2 sides = 0.15 percentage points
        assert bd["fee_pct"] == pytest.approx(0.15)

    def test_tier1_slippage_is_percentage_not_fraction(self):
        from Fast_Swarm.Backtest.Services.backtest_service import get_trading_costs_breakdown

        bd = get_trading_costs_breakdown("BTC")
        # 1 bps * 2 sides / 100 = 0.02 percentage points
        assert bd["slippage_pct"] == pytest.approx(0.02)

    def test_total_pct_equals_parts(self):
        from Fast_Swarm.Backtest.Services.backtest_service import get_trading_costs_breakdown

        bd = get_trading_costs_breakdown("BTC")
        assert bd["total_pct"] == pytest.approx(bd["fee_pct"] + bd["slippage_pct"] + bd["spread_pct"])

    def test_tier4_costs_higher_than_tier1(self):
        from Fast_Swarm.Backtest.Services.backtest_service import get_trading_costs_breakdown

        btc = get_trading_costs_breakdown("BTC")
        shib = get_trading_costs_breakdown("SHIB")
        assert shib["total_pct"] > btc["total_pct"]
