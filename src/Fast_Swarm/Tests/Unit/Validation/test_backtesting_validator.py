"""
Unit tests for BacktestingValidator.

Spec / acceptance criteria
--------------------------
validate_entry_before_exit
  - AC1: entry_ts < exit_ts → valid
  - AC2: entry_ts >= exit_ts → invalid (temporal inversion)
  - AC3: negative timestamps → invalid
  - AC4: non-integer arguments → invalid

validate_pnl_calculation
  - AC1: valid long or short with positive prices/sizes → valid
  - AC2: both winning AND losing trades are structurally valid
  - AC3: invalid direction → invalid
  - AC4: zero or negative prices → invalid
  - AC5: zero or negative sizes → invalid

validate_trade_consistency
  - AC1: trade dict with all required fields and valid types → valid
  - AC2: missing any required field → invalid
  - AC3: entry_price or exit_price non-numeric or non-positive → invalid
  - AC4: invalid direction → invalid
  - AC5: losing trades (long entry > exit) are structurally valid

validate_backtest_config
  - AC1: defaults within bounds → valid
  - AC2: warmup_candles [50, 1000] boundary enforcement
  - AC3: max_hold_candles [1, 1000] boundary enforcement
  - AC4: max_position_pct (0, 1.0] enforcement
  - AC5: stop_loss_pct (0, 1.0] enforcement
  - AC6: take_profit_pct > 0 enforcement

validate_circuit_breaker_consistency
  - AC1: triggered=True when actual_drawdown >= threshold → valid
  - AC2: triggered=False when actual_drawdown < threshold → valid
  - AC3: mismatch (triggered=True but below threshold) → invalid
  - AC4: mismatch (triggered=False but above threshold) → invalid
  - AC5: peak_balance=0 → invalid
  - AC6: current > peak (gain, no drawdown) handled correctly
"""

import pytest

from src.Fast_Swarm.Validation.backtesting_validator import (
    BacktestingValidationError,
    validate_backtest_config,
    validate_circuit_breaker_consistency,
    validate_entry_before_exit,
    validate_pnl_calculation,
    validate_trade_consistency,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_trade(**overrides):
    base = {
        "trade_id": "t_001",
        "agent_id": "agent_abc",
        "asset": "BTC",
        "direction": "long",
        "entry_price": 50000.0,
        "exit_price": 55000.0,
        "pnl_pct": 10.0,
    }
    base.update(overrides)
    return base


def _valid_config(**overrides):
    base = {
        "min_candles_warmup": 200,
        "max_hold_candles": 168,
        "max_position_pct": 0.25,
        "stop_loss_pct": 0.10,
        "take_profit_pct": 0.25,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# validate_entry_before_exit
# ---------------------------------------------------------------------------


class TestEntryBeforeExit:
    """Contract: entry_ts must be a non-negative int strictly less than exit_ts."""

    def test_happy_path_wide_gap(self):
        ok, msg = validate_entry_before_exit(0, 1_000_000)
        assert ok
        assert msg == ""

    def test_happy_path_minimal_gap(self):
        ok, msg = validate_entry_before_exit(1_700_000_000_000, 1_700_000_000_001)
        assert ok
        assert msg == ""

    def test_equal_timestamps_invalid(self):
        ok, msg = validate_entry_before_exit(100, 100)
        assert not ok
        assert "before exit" in msg

    def test_entry_after_exit_invalid(self):
        ok, msg = validate_entry_before_exit(200, 100)
        assert not ok
        assert "before exit" in msg

    def test_negative_entry_invalid(self):
        ok, msg = validate_entry_before_exit(-1, 100)
        assert not ok
        assert "Invalid timestamps" in msg

    def test_negative_exit_invalid(self):
        ok, msg = validate_entry_before_exit(0, -1)
        assert not ok
        assert "Invalid timestamps" in msg

    def test_non_integer_entry_invalid(self):
        ok, msg = validate_entry_before_exit(1.5, 100)  # type: ignore[arg-type]
        assert not ok
        assert "integers" in msg

    def test_non_integer_exit_invalid(self):
        ok, msg = validate_entry_before_exit(100, "200")  # type: ignore[arg-type]
        assert not ok
        assert "integers" in msg

    def test_zero_entry_valid(self):
        """Zero is a valid epoch timestamp (Unix epoch origin)."""
        ok, msg = validate_entry_before_exit(0, 1)
        assert ok


# ---------------------------------------------------------------------------
# validate_pnl_calculation
# ---------------------------------------------------------------------------


class TestPnlCalculation:
    """Contract: validate structural integrity of PnL inputs; outcome (win/loss) is irrelevant."""

    def test_profitable_long_valid(self):
        ok, msg = validate_pnl_calculation(50000, 55000, "long", 1000, 1000)
        assert ok, msg

    def test_losing_long_valid(self):
        """A trade where price moved against position is still a valid record."""
        ok, msg = validate_pnl_calculation(55000, 50000, "long", 1000, 1000)
        assert ok, msg

    def test_profitable_short_valid(self):
        ok, msg = validate_pnl_calculation(55000, 50000, "short", 1000, 1000)
        assert ok, msg

    def test_losing_short_valid(self):
        ok, msg = validate_pnl_calculation(50000, 55000, "short", 1000, 1000)
        assert ok, msg

    def test_mismatched_sizes_valid(self):
        """Entry size and exit size may differ (partial fills, slippage)."""
        ok, msg = validate_pnl_calculation(50000, 51000, "long", 1000, 950)
        assert ok, msg

    def test_invalid_direction(self):
        ok, msg = validate_pnl_calculation(50000, 55000, "hold", 1000, 1000)
        assert not ok
        assert "Invalid direction" in msg

    def test_zero_entry_price(self):
        ok, msg = validate_pnl_calculation(0, 55000, "long", 1000, 1000)
        assert not ok
        assert "Invalid prices" in msg

    def test_zero_exit_price(self):
        ok, msg = validate_pnl_calculation(50000, 0, "long", 1000, 1000)
        assert not ok
        assert "Invalid prices" in msg

    def test_negative_entry_price(self):
        ok, msg = validate_pnl_calculation(-100, 55000, "long", 1000, 1000)
        assert not ok
        assert "Invalid prices" in msg

    def test_zero_entry_size(self):
        ok, msg = validate_pnl_calculation(50000, 55000, "long", 0, 1000)
        assert not ok
        assert "Invalid sizes" in msg

    def test_negative_exit_size(self):
        ok, msg = validate_pnl_calculation(50000, 55000, "long", 1000, -1)
        assert not ok
        assert "Invalid sizes" in msg

    def test_breakeven_trade_valid(self):
        """Entry == exit is a valid (zero-PnL) trade."""
        ok, msg = validate_pnl_calculation(50000, 50000, "long", 1000, 1000)
        assert ok, msg


# ---------------------------------------------------------------------------
# validate_trade_consistency
# ---------------------------------------------------------------------------


class TestTradeConsistency:
    """Contract: trade record must have all required fields with valid types; losses are valid."""

    def test_valid_winning_long(self):
        ok, msg = validate_trade_consistency(_valid_trade())
        assert ok, msg

    def test_valid_losing_long(self):
        """A losing long trade is structurally valid."""
        ok, msg = validate_trade_consistency(_valid_trade(entry_price=55000, exit_price=50000, pnl_pct=-9.09))
        assert ok, msg

    def test_valid_short(self):
        ok, msg = validate_trade_consistency(_valid_trade(direction="short"))
        assert ok, msg

    def test_missing_trade_id(self):
        trade = _valid_trade()
        del trade["trade_id"]
        ok, msg = validate_trade_consistency(trade)
        assert not ok
        assert "trade_id" in msg

    def test_missing_agent_id(self):
        trade = _valid_trade()
        del trade["agent_id"]
        ok, msg = validate_trade_consistency(trade)
        assert not ok
        assert "agent_id" in msg

    def test_missing_pnl_pct(self):
        trade = _valid_trade()
        del trade["pnl_pct"]
        ok, msg = validate_trade_consistency(trade)
        assert not ok
        assert "pnl_pct" in msg

    def test_null_required_field(self):
        ok, msg = validate_trade_consistency(_valid_trade(entry_price=None))
        assert not ok
        assert "entry_price" in msg

    def test_entry_price_non_numeric(self):
        ok, msg = validate_trade_consistency(_valid_trade(entry_price="fifty_k"))
        assert not ok
        assert "entry_price" in msg

    def test_exit_price_non_numeric(self):
        ok, msg = validate_trade_consistency(_valid_trade(exit_price="fifty_k"))
        assert not ok
        assert "exit_price" in msg

    def test_entry_price_zero(self):
        ok, msg = validate_trade_consistency(_valid_trade(entry_price=0))
        assert not ok
        assert "entry_price" in msg

    def test_exit_price_negative(self):
        ok, msg = validate_trade_consistency(_valid_trade(exit_price=-1))
        assert not ok
        assert "exit_price" in msg

    def test_invalid_direction(self):
        ok, msg = validate_trade_consistency(_valid_trade(direction="hold"))
        assert not ok
        assert "direction" in msg.lower() or "Invalid" in msg


# ---------------------------------------------------------------------------
# validate_backtest_config
# ---------------------------------------------------------------------------


class TestBacktestConfig:
    """Contract: configuration bounds prevent unrealistic or degenerate backtests."""

    def test_valid_defaults(self):
        ok, msg = validate_backtest_config(_valid_config())
        assert ok, msg

    # warmup_candles

    def test_warmup_at_lower_bound(self):
        ok, msg = validate_backtest_config(_valid_config(min_candles_warmup=50))
        assert ok, msg

    def test_warmup_below_lower_bound(self):
        ok, msg = validate_backtest_config(_valid_config(min_candles_warmup=49))
        assert not ok
        assert "Warmup" in msg

    def test_warmup_at_upper_bound(self):
        ok, msg = validate_backtest_config(_valid_config(min_candles_warmup=1000))
        assert ok, msg

    def test_warmup_above_upper_bound(self):
        ok, msg = validate_backtest_config(_valid_config(min_candles_warmup=1001))
        assert not ok
        assert "Warmup" in msg

    def test_warmup_non_integer(self):
        ok, msg = validate_backtest_config(_valid_config(min_candles_warmup=200.5))
        assert not ok
        assert "Warmup" in msg

    # max_hold_candles

    def test_max_hold_at_lower_bound(self):
        ok, msg = validate_backtest_config(_valid_config(max_hold_candles=1))
        assert ok, msg

    def test_max_hold_below_lower_bound(self):
        ok, msg = validate_backtest_config(_valid_config(max_hold_candles=0))
        assert not ok
        assert "Max hold" in msg

    def test_max_hold_above_upper_bound(self):
        ok, msg = validate_backtest_config(_valid_config(max_hold_candles=1001))
        assert not ok
        assert "Max hold" in msg

    # max_position_pct

    def test_position_at_max(self):
        ok, msg = validate_backtest_config(_valid_config(max_position_pct=1.0))
        assert ok, msg

    def test_position_above_100pct(self):
        ok, msg = validate_backtest_config(_valid_config(max_position_pct=1.01))
        assert not ok
        assert "position" in msg.lower()

    def test_position_at_zero(self):
        ok, msg = validate_backtest_config(_valid_config(max_position_pct=0))
        assert not ok

    # stop_loss_pct

    def test_stop_loss_at_max(self):
        ok, msg = validate_backtest_config(_valid_config(stop_loss_pct=1.0))
        assert ok, msg

    def test_stop_loss_above_100pct(self):
        ok, msg = validate_backtest_config(_valid_config(stop_loss_pct=1.01))
        assert not ok

    def test_stop_loss_at_zero(self):
        ok, msg = validate_backtest_config(_valid_config(stop_loss_pct=0))
        assert not ok

    # take_profit_pct

    def test_take_profit_at_zero(self):
        ok, msg = validate_backtest_config(_valid_config(take_profit_pct=0))
        assert not ok

    def test_take_profit_small_positive(self):
        ok, msg = validate_backtest_config(_valid_config(take_profit_pct=0.001))
        assert ok, msg


# ---------------------------------------------------------------------------
# validate_circuit_breaker_consistency
# ---------------------------------------------------------------------------


class TestCircuitBreakerConsistency:
    """Contract: circuit breaker trigger flag must match the actual drawdown vs threshold."""

    def test_triggered_correctly_at_threshold(self):
        """Exactly at threshold: should trigger."""
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=True,
            current_balance=7500,
            peak_balance=10000,
        )
        assert ok, msg

    def test_not_triggered_when_below_threshold(self):
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=9000,
            peak_balance=10000,
        )
        assert ok, msg

    def test_triggered_when_above_threshold(self):
        """Drawdown 40% > threshold 25% → must be triggered."""
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=True,
            current_balance=6000,
            peak_balance=10000,
        )
        assert ok, msg

    def test_false_positive_trigger(self):
        """Triggered=True but actual drawdown 10% < 25% threshold → inconsistency."""
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=True,
            current_balance=9000,
            peak_balance=10000,
        )
        assert not ok
        assert "Trigger mismatch" in msg or "inconsistency" in msg.lower()

    def test_missed_trigger(self):
        """Triggered=False but actual drawdown 30% > 25% threshold → missed trigger."""
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=7000,
            peak_balance=10000,
        )
        assert not ok
        assert "Trigger mismatch" in msg or "inconsistency" in msg.lower()

    def test_zero_peak_balance_invalid(self):
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=0,
            peak_balance=0,
        )
        assert not ok
        assert "peak_balance" in msg

    def test_current_above_peak_no_trigger(self):
        """Account value above historical peak → zero drawdown → should not trigger."""
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=False,
            current_balance=11000,
            peak_balance=10000,
        )
        assert ok, msg

    def test_exactly_at_threshold_must_trigger(self):
        """25% drawdown against 25% threshold: >= means trigger."""
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct=25.0,
            circuit_breaker_triggered=True,
            current_balance=7500.0,
            peak_balance=10000.0,
        )
        assert ok, msg

    def test_non_numeric_drawdown_pct(self):
        ok, msg = validate_circuit_breaker_consistency(
            max_drawdown_pct="25%",  # type: ignore[arg-type]
            circuit_breaker_triggered=True,
            current_balance=7500,
            peak_balance=10000,
        )
        assert not ok
        assert "numeric" in msg
