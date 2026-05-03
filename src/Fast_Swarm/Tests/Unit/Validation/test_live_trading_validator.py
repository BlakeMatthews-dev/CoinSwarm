"""
Live Trading Validator Tests - CONTRACT-BASED (EDD)

Covers every pre-order safety check and the composite gate.
Tests are intentionally exhaustive: real money is at stake.
"""

import math

import pytest

from Fast_Swarm.Validation.live_trading_validator import (
    ALLOWED_SYMBOLS,
    MAX_CONCURRENT_POSITIONS,
    MAX_DAILY_LOSS_PCT,
    MAX_NOTIONAL_USD_PER_TRADE,
    MAX_POSITION_PCT,
    MAX_PRICE_DEVIATION_PCT,
    MAX_SLIPPAGE_PCT,
    MIN_ORDER_SIZE_USD,
    validate_account_balance,
    validate_concurrent_positions,
    validate_daily_loss_limit,
    validate_max_notional,
    validate_order_price_sanity,
    validate_position_size,
    validate_pre_order,
    validate_slippage,
    validate_symbol_allowed,
)

# =============================================================================
# validate_account_balance
# =============================================================================


class TestValidateAccountBalance:
    def test_sufficient_balance_passes(self):
        ok, msg = validate_account_balance(1000.0, 100.0)
        assert ok is True
        assert msg == ""

    def test_exact_balance_passes(self):
        ok, msg = validate_account_balance(100.0, 100.0)
        assert ok is True

    def test_insufficient_balance_fails(self):
        ok, msg = validate_account_balance(50.0, 100.0)
        assert ok is False
        assert "Insufficient" in msg

    def test_order_below_minimum_fails(self):
        ok, msg = validate_account_balance(1000.0, MIN_ORDER_SIZE_USD - 0.01)
        assert ok is False
        assert "minimum" in msg.lower()

    def test_negative_balance_fails(self):
        ok, msg = validate_account_balance(-1.0, 10.0)
        assert ok is False
        assert "negative" in msg.lower()

    def test_nan_balance_fails(self):
        ok, msg = validate_account_balance(float("nan"), 100.0)
        assert ok is False
        assert "finite" in msg.lower()

    def test_inf_order_size_fails(self):
        ok, msg = validate_account_balance(1000.0, float("inf"))
        assert ok is False
        assert "finite" in msg.lower()

    def test_non_numeric_fails(self):
        ok, msg = validate_account_balance("1000", 100.0)
        assert ok is False
        assert "numeric" in msg.lower()

    def test_zero_balance_order_at_minimum_fails(self):
        ok, msg = validate_account_balance(0.0, MIN_ORDER_SIZE_USD)
        assert ok is False


# =============================================================================
# validate_position_size
# =============================================================================


class TestValidatePositionSize:
    def test_within_cap_passes_unchanged(self):
        ok, msg, adj = validate_position_size(200.0, 1000.0, max_position_pct=0.25)
        assert ok is True
        assert adj == 200.0  # 200 < 250 cap

    def test_at_cap_passes(self):
        ok, msg, adj = validate_position_size(250.0, 1000.0, max_position_pct=0.25)
        assert ok is True
        assert adj == 250.0

    def test_exceeds_cap_is_capped(self):
        ok, msg, adj = validate_position_size(400.0, 1000.0, max_position_pct=0.25)
        assert ok is True
        assert adj == pytest.approx(250.0)
        assert "capped" in msg.lower()

    def test_zero_balance_fails(self):
        ok, msg, adj = validate_position_size(100.0, 0.0)
        assert ok is False
        assert adj == 0.0

    def test_negative_balance_fails(self):
        ok, msg, adj = validate_position_size(100.0, -500.0)
        assert ok is False

    def test_invalid_pct_fails(self):
        ok, msg, adj = validate_position_size(100.0, 1000.0, max_position_pct=0.0)
        assert ok is False

    def test_pct_over_one_fails(self):
        ok, msg, adj = validate_position_size(100.0, 1000.0, max_position_pct=1.5)
        assert ok is False

    def test_nan_size_fails(self):
        ok, msg, adj = validate_position_size(float("nan"), 1000.0)
        assert ok is False
        assert adj == 0.0

    def test_non_numeric_fails(self):
        ok, msg, adj = validate_position_size("big", 1000.0)
        assert ok is False


# =============================================================================
# validate_daily_loss_limit
# =============================================================================


class TestValidateDailyLossLimit:
    def test_no_loss_passes(self):
        ok, msg = validate_daily_loss_limit(0.0, 10000.0)
        assert ok is True

    def test_profit_passes(self):
        ok, msg = validate_daily_loss_limit(500.0, 10000.0)
        assert ok is True

    def test_loss_below_threshold_passes(self):
        # 4% loss, threshold 5%
        ok, msg = validate_daily_loss_limit(-400.0, 10000.0, max_daily_loss_pct=0.05)
        assert ok is True

    def test_loss_exactly_at_threshold_fails(self):
        ok, msg = validate_daily_loss_limit(-500.0, 10000.0, max_daily_loss_pct=0.05)
        assert ok is False
        assert "limit" in msg.lower()

    def test_loss_above_threshold_fails(self):
        ok, msg = validate_daily_loss_limit(-600.0, 10000.0, max_daily_loss_pct=0.05)
        assert ok is False

    def test_zero_balance_fails(self):
        ok, msg = validate_daily_loss_limit(-100.0, 0.0)
        assert ok is False

    def test_nan_pnl_fails(self):
        ok, msg = validate_daily_loss_limit(float("nan"), 10000.0)
        assert ok is False

    def test_invalid_threshold_fails(self):
        ok, msg = validate_daily_loss_limit(-100.0, 10000.0, max_daily_loss_pct=0.0)
        assert ok is False

    def test_non_numeric_fails(self):
        ok, msg = validate_daily_loss_limit("loss", 10000.0)
        assert ok is False


# =============================================================================
# validate_symbol_allowed
# =============================================================================


class TestValidateSymbolAllowed:
    def test_btc_allowed(self):
        ok, msg = validate_symbol_allowed("BTC-USDT")
        assert ok is True

    def test_eth_allowed(self):
        ok, msg = validate_symbol_allowed("ETH-USDT")
        assert ok is True

    def test_sol_allowed(self):
        ok, msg = validate_symbol_allowed("SOL-USDT")
        assert ok is True

    def test_unknown_symbol_rejected(self):
        ok, msg = validate_symbol_allowed("FAKECOIN-USDT")
        assert ok is False
        assert "FAKECOIN-USDT" in msg

    def test_custom_allowlist(self):
        ok, msg = validate_symbol_allowed("XRP-USDT", allowed={"XRP-USDT"})
        assert ok is True

    def test_not_in_custom_allowlist_rejected(self):
        ok, msg = validate_symbol_allowed("BTC-USDT", allowed={"ETH-USDT"})
        assert ok is False

    def test_empty_string_rejected(self):
        ok, msg = validate_symbol_allowed("")
        assert ok is False

    def test_non_string_rejected(self):
        ok, msg = validate_symbol_allowed(None)
        assert ok is False


# =============================================================================
# validate_order_price_sanity
# =============================================================================


class TestValidateOrderPriceSanity:
    def test_exact_match_passes(self):
        ok, msg = validate_order_price_sanity(50000.0, 50000.0)
        assert ok is True

    def test_small_buffer_passes(self):
        # 0.1% buffer is expected for limit orders
        ok, msg = validate_order_price_sanity(50050.0, 50000.0)
        assert ok is True

    def test_exceeds_deviation_fails(self):
        # 3% deviation, max 2%
        ok, msg = validate_order_price_sanity(51500.0, 50000.0)
        assert ok is False
        assert "deviates" in msg.lower()

    def test_exactly_at_limit_passes(self):
        # Exactly 2% deviation
        ok, msg = validate_order_price_sanity(51000.0, 50000.0)
        assert ok is True

    def test_zero_limit_price_fails(self):
        ok, msg = validate_order_price_sanity(0.0, 50000.0)
        assert ok is False

    def test_zero_current_price_fails(self):
        ok, msg = validate_order_price_sanity(50000.0, 0.0)
        assert ok is False

    def test_negative_price_fails(self):
        ok, msg = validate_order_price_sanity(-1.0, 50000.0)
        assert ok is False

    def test_nan_fails(self):
        ok, msg = validate_order_price_sanity(float("nan"), 50000.0)
        assert ok is False

    def test_inf_fails(self):
        ok, msg = validate_order_price_sanity(float("inf"), 50000.0)
        assert ok is False

    def test_non_numeric_fails(self):
        ok, msg = validate_order_price_sanity("50000", 50000.0)
        assert ok is False

    def test_custom_deviation_limit(self):
        # 5% deviation, custom 10% max → passes
        ok, msg = validate_order_price_sanity(55000.0, 50000.0, max_deviation_pct=10.0)
        assert ok is True


# =============================================================================
# validate_concurrent_positions
# =============================================================================


class TestValidateConcurrentPositions:
    def test_zero_positions_passes(self):
        ok, msg = validate_concurrent_positions(0)
        assert ok is True

    def test_one_below_limit_passes(self):
        ok, msg = validate_concurrent_positions(MAX_CONCURRENT_POSITIONS - 1)
        assert ok is True

    def test_at_limit_fails(self):
        ok, msg = validate_concurrent_positions(MAX_CONCURRENT_POSITIONS)
        assert ok is False
        assert "limit" in msg.lower()

    def test_above_limit_fails(self):
        ok, msg = validate_concurrent_positions(MAX_CONCURRENT_POSITIONS + 3)
        assert ok is False

    def test_negative_count_fails(self):
        ok, msg = validate_concurrent_positions(-1)
        assert ok is False

    def test_zero_max_concurrent_fails(self):
        ok, msg = validate_concurrent_positions(0, max_concurrent=0)
        assert ok is False

    def test_custom_limit(self):
        ok, msg = validate_concurrent_positions(3, max_concurrent=3)
        assert ok is False  # AT limit = no new positions

    def test_non_integer_fails(self):
        ok, msg = validate_concurrent_positions(2.5)
        assert ok is False


# =============================================================================
# validate_slippage
# =============================================================================


class TestValidateSlippage:
    def test_zero_slippage_passes(self):
        ok, msg = validate_slippage(50000.0, 50000.0)
        assert ok is True

    def test_acceptable_slippage_passes(self):
        # 0.5% slippage, limit 1%
        ok, msg = validate_slippage(50250.0, 50000.0)
        assert ok is True

    def test_excessive_slippage_fails(self):
        # 2% slippage, limit 1%
        ok, msg = validate_slippage(51000.0, 50000.0)
        assert ok is False
        assert "slippage" in msg.lower()

    def test_exactly_at_threshold_passes(self):
        ok, msg = validate_slippage(50500.0, 50000.0)
        assert ok is True

    def test_fill_below_requested_also_checked(self):
        # Slippage is absolute — shouldn't matter which direction
        ok, msg = validate_slippage(49000.0, 50000.0)
        assert ok is False

    def test_zero_fill_price_fails(self):
        ok, msg = validate_slippage(0.0, 50000.0)
        assert ok is False

    def test_zero_requested_price_fails(self):
        ok, msg = validate_slippage(50000.0, 0.0)
        assert ok is False

    def test_nan_fails(self):
        ok, msg = validate_slippage(float("nan"), 50000.0)
        assert ok is False

    def test_custom_tolerance(self):
        # 3% slippage allowed
        ok, msg = validate_slippage(51500.0, 50000.0, max_slippage_pct=5.0)
        assert ok is True

    def test_non_numeric_fails(self):
        ok, msg = validate_slippage("fill", 50000.0)
        assert ok is False


# =============================================================================
# validate_pre_order (composite gate)
# =============================================================================


class TestValidatePreOrder:
    """Composite gate: all individual checks must pass."""

    def _good_kwargs(self, **overrides):
        defaults = {
            "symbol": "BTC-USDT",
            "order_size_usd": 200.0,
            "limit_price": 50050.0,  # 0.1% buffer
            "current_price": 50000.0,
            "available_balance_usd": 5000.0,
            "total_balance_usd": 10000.0,
            "open_positions_count": 2,
            "session_pnl_usd": 0.0,
        }
        defaults.update(overrides)
        return defaults

    def test_all_valid_passes(self):
        ok, errors, adj_size = validate_pre_order(**self._good_kwargs())
        assert ok is True
        assert errors == []
        assert adj_size == pytest.approx(200.0)

    def test_bad_symbol_fails(self):
        ok, errors, adj_size = validate_pre_order(**self._good_kwargs(symbol="FAKECOIN-USDT"))
        assert ok is False
        assert any("DOGE" in e for e in errors)
        assert adj_size == 0.0

    def test_daily_loss_exceeded_fails(self):
        ok, errors, adj_size = validate_pre_order(**self._good_kwargs(session_pnl_usd=-600.0))
        assert ok is False
        assert any("loss" in e.lower() for e in errors)

    def test_at_position_limit_fails(self):
        ok, errors, adj_size = validate_pre_order(**self._good_kwargs(open_positions_count=MAX_CONCURRENT_POSITIONS))
        assert ok is False
        assert any("limit" in e.lower() for e in errors)

    def test_stale_price_fails(self):
        # 5% deviation
        ok, errors, adj_size = validate_pre_order(**self._good_kwargs(limit_price=52500.0, current_price=50000.0))
        assert ok is False
        assert any("deviates" in e.lower() for e in errors)

    def test_insufficient_balance_fails(self):
        ok, errors, adj_size = validate_pre_order(**self._good_kwargs(available_balance_usd=50.0, order_size_usd=200.0))
        assert ok is False
        assert any("insufficient" in e.lower() for e in errors)

    def test_size_capped_by_kelly_but_still_valid(self):
        # Request 30% of balance (over 25% cap), available balance is fine.
        # max_notional_usd is raised to focus this test on Kelly clamping only;
        # the notional-cap behaviour is covered by TestValidatePreOrderMaxNotional.
        ok, errors, adj_size = validate_pre_order(
            **self._good_kwargs(order_size_usd=3000.0, available_balance_usd=5000.0),
            max_notional_usd=10_000.0,
        )
        assert ok is True
        assert adj_size == pytest.approx(2500.0)  # 25% of 10000

    def test_multiple_failures_all_reported(self):
        ok, errors, _ = validate_pre_order(
            **self._good_kwargs(
                symbol="FAKECOIN-USDT",
                session_pnl_usd=-800.0,
            )
        )
        assert ok is False
        assert len(errors) >= 2

    def test_zero_balance_fails(self):
        ok, errors, adj_size = validate_pre_order(**self._good_kwargs(total_balance_usd=0.0))
        assert ok is False
        assert adj_size == 0.0


# =============================================================================
# Constant sanity checks
# =============================================================================


class TestConstants:
    def test_max_position_pct_is_25_percent(self):
        assert MAX_POSITION_PCT == pytest.approx(0.25)

    def test_max_concurrent_positions_is_5(self):
        assert MAX_CONCURRENT_POSITIONS == 5

    def test_max_daily_loss_is_5_percent(self):
        assert MAX_DAILY_LOSS_PCT == pytest.approx(0.05)

    def test_max_price_deviation_is_2_percent(self):
        assert MAX_PRICE_DEVIATION_PCT == pytest.approx(2.0)

    def test_max_slippage_is_1_percent(self):
        assert MAX_SLIPPAGE_PCT == pytest.approx(1.0)

    def test_min_order_size_is_10_usd(self):
        assert MIN_ORDER_SIZE_USD == pytest.approx(10.0)

    def test_allowed_symbols_contains_trio_assets(self):
        assert "BTC-USDT" in ALLOWED_SYMBOLS
        assert "ETH-USDT" in ALLOWED_SYMBOLS
        assert "SOL-USDT" in ALLOWED_SYMBOLS

    def test_max_notional_default_is_500_usd(self):
        # RISK-1: env-configurable absolute ceiling; default 500 per spec.
        # Note: this is the *module-imported* constant; tests that override
        # the env var must reload the module to observe the new default.
        assert MAX_NOTIONAL_USD_PER_TRADE == pytest.approx(500.0)


# =============================================================================
# RISK-1: validate_max_notional
# =============================================================================
#
# Feature: RISK-1 — Absolute per-trade max-notional cap
#
#   Background:
#     Given a MAX_NOTIONAL_USD_PER_TRADE cap of 500 USD
#
#   Scenario: Notional below cap passes
#     When validate_max_notional is called with notional=400 cap=500
#     Then ok is True
#
#   Scenario: Notional at cap passes (boundary)
#     When validate_max_notional is called with notional=500 cap=500
#     Then ok is True
#
#   Scenario: Notional just above cap fails
#     When validate_max_notional is called with notional=500.01 cap=500
#     Then ok is False
#     And the message contains "max notional"
#
#   Scenario: Kelly-clamped size still over cap is rejected
#     Given a balance of $1M and a Kelly fraction of 25%
#     When the position-size validator clamps to $250,000
#     And validate_max_notional is called with notional=250000 cap=500
#     Then ok is False
#     And the message contains the cap value
#
#   Scenario: Composite gate rejects on max-notional
#     When validate_pre_order is called with order_size_usd=$250,000
#     And max_notional_usd=500
#     Then ok is False
#     And errors contain a "max notional" message
#
#   Scenario: NaN / non-numeric / negative inputs all fail


class TestValidateMaxNotional:
    def test_below_cap_passes(self):
        ok, msg = validate_max_notional(400.0, 500.0)
        assert ok is True
        assert msg == ""

    def test_at_cap_passes(self):
        # Boundary: equal-to-cap is acceptable.
        ok, msg = validate_max_notional(500.0, 500.0)
        assert ok is True

    def test_just_above_cap_fails(self):
        ok, msg = validate_max_notional(500.01, 500.0)
        assert ok is False
        assert "max notional" in msg.lower()

    def test_kelly_clamped_size_still_caught(self):
        # Acceptance #6: balance=$1M, Kelly=25% (i.e., $250k post-Kelly), cap=$500.
        # validate_max_notional sees only the post-Kelly value; it must still reject.
        ok, msg = validate_max_notional(250_000.0, 500.0)
        assert ok is False
        assert "500" in msg

    def test_zero_size_passes(self):
        # Zero size is below any positive cap.
        ok, msg = validate_max_notional(0.0, 500.0)
        assert ok is True

    def test_negative_size_fails(self):
        ok, msg = validate_max_notional(-1.0, 500.0)
        assert ok is False

    def test_nan_fails(self):
        ok, msg = validate_max_notional(float("nan"), 500.0)
        assert ok is False
        assert "finite" in msg.lower()

    def test_inf_fails(self):
        ok, msg = validate_max_notional(float("inf"), 500.0)
        assert ok is False

    def test_non_numeric_fails(self):
        ok, msg = validate_max_notional("250", 500.0)
        assert ok is False

    def test_zero_cap_invalid(self):
        # A zero cap is meaningless; the validator must refuse rather than
        # silently allow every order.
        ok, msg = validate_max_notional(100.0, 0.0)
        assert ok is False

    def test_negative_cap_invalid(self):
        ok, msg = validate_max_notional(100.0, -1.0)
        assert ok is False


# =============================================================================
# RISK-1: validate_pre_order integration
# =============================================================================


class TestValidatePreOrderMaxNotional:
    """RISK-1 acceptance criterion 3: cap fires AFTER Kelly clamp."""

    def _good_kwargs(self, **overrides):
        defaults = {
            "symbol": "BTC-USDT",
            "order_size_usd": 200.0,
            "limit_price": 50050.0,
            "current_price": 50000.0,
            "available_balance_usd": 5000.0,
            "total_balance_usd": 10000.0,
            "open_positions_count": 2,
            "session_pnl_usd": 0.0,
        }
        defaults.update(overrides)
        return defaults

    def test_default_cap_500_rejects_huge_kelly_clamped_request(self):
        # Acceptance #6: $1M balance, Kelly clamps requested $400k to $250k,
        # default cap=$500: composite gate must still reject pre-flight.
        ok, errors, adj_size = validate_pre_order(
            **self._good_kwargs(
                order_size_usd=400_000.0,
                available_balance_usd=1_000_000.0,
                total_balance_usd=1_000_000.0,
            )
        )
        assert ok is False
        assert any("max notional" in e.lower() for e in errors)
        assert adj_size == 0.0

    def test_explicit_cap_kwarg_overrides_default(self):
        # A higher per-call cap allows a larger order to pass the same
        # composite gate that the default 500 would have rejected.
        ok, errors, adj_size = validate_pre_order(
            **self._good_kwargs(
                order_size_usd=2000.0,
                available_balance_usd=10_000.0,
                total_balance_usd=10_000.0,
            ),
            max_notional_usd=5000.0,
        )
        assert ok is True, f"Errors: {errors}"
        assert adj_size == pytest.approx(2000.0)

    def test_post_kelly_at_cap_passes(self):
        # Boundary: Kelly clamps to exactly the cap.
        ok, errors, adj_size = validate_pre_order(
            **self._good_kwargs(
                order_size_usd=500.0,
                total_balance_usd=2000.0,  # 25% = 500
                available_balance_usd=2000.0,
            ),
            max_notional_usd=500.0,
        )
        assert ok is True
        assert adj_size == pytest.approx(500.0)

    def test_post_kelly_one_cent_above_cap_rejects(self):
        # 25% of 2000.04 = 500.01, just barely above the cap.
        ok, errors, _ = validate_pre_order(
            **self._good_kwargs(
                order_size_usd=500.01,
                total_balance_usd=2000.04,
                available_balance_usd=2000.04,
            ),
            max_notional_usd=500.0,
        )
        assert ok is False
        assert any("max notional" in e.lower() for e in errors)

    def test_max_notional_failure_reported_in_errors_list(self):
        # Multiple-failure aggregation: the cap message appears alongside
        # other failures; it isn't swallowed by short-circuit logic.
        ok, errors, _ = validate_pre_order(
            **self._good_kwargs(
                symbol="FAKECOIN-USDT",
                order_size_usd=400_000.0,
                available_balance_usd=1_000_000.0,
                total_balance_usd=1_000_000.0,
            )
        )
        assert ok is False
        assert len(errors) >= 2
        assert any("max notional" in e.lower() for e in errors)
