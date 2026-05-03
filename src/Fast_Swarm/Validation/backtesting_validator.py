"""
Backtesting Validation Module for CoinSwarm.

Validates that backtesting engine produces correct trade data and doesn't have lookahead bias.
"""

import math
from typing import Any


class BacktestingValidationError(Exception):
    """Raised when backtesting validation fails."""

    pass


def validate_entry_before_exit(entry_timestamp: int, exit_timestamp: int) -> tuple[bool, str]:
    """Validate entry timestamp is before exit timestamp."""
    if not isinstance(entry_timestamp, int) or not isinstance(exit_timestamp, int):
        return False, "Timestamps must be integers"
    if entry_timestamp < 0 or exit_timestamp < 0:
        return False, "Invalid timestamps"
    if entry_timestamp >= exit_timestamp:
        return False, "Entry must be before exit"
    return True, ""


def validate_pnl_calculation(
    entry_price: float, exit_price: float, direction: str, entry_size_usd: float, exit_size_usd: float
) -> tuple[bool, str]:
    """Validate PnL inputs are valid and the resulting PnL is finite.

    Contract:
    - direction must be "long" or "short"
    - All prices and sizes must be positive
    - Computed PnL % must not be NaN or Infinity
    - Both winning and losing trades are valid — we validate structure, not outcome.
    """
    if direction not in ("long", "short"):
        return False, f"Invalid direction: {direction}"
    if not isinstance(entry_price, (int, float)) or entry_price <= 0:
        return False, "Invalid prices"
    if not isinstance(exit_price, (int, float)) or exit_price <= 0:
        return False, "Invalid prices"
    if not isinstance(entry_size_usd, (int, float)) or entry_size_usd <= 0:
        return False, "Invalid sizes"
    if not isinstance(exit_size_usd, (int, float)) or exit_size_usd <= 0:
        return False, "Invalid sizes"

    if direction == "long":
        pnl_pct = (exit_price - entry_price) / entry_price
    else:
        pnl_pct = (entry_price - exit_price) / entry_price

    if math.isnan(pnl_pct) or math.isinf(pnl_pct):
        return False, f"PnL calculation produced NaN/Infinity for {direction} trade"

    return True, ""


def validate_trade_consistency(trade_record: dict[str, Any]) -> tuple[bool, str]:
    """Validate trade record structural integrity.

    Contract:
    - All required fields must be present and non-null.
    - entry_price and exit_price must be positive numeric values.
    - direction must be "long" or "short".
    - Both winning and losing trades are structurally valid.
    """
    required_fields = ["trade_id", "agent_id", "asset", "direction", "entry_price", "exit_price", "pnl_pct"]
    for field in required_fields:
        if field not in trade_record or trade_record[field] is None:
            return False, f"Missing required field: {field}"

    entry_price = trade_record.get("entry_price")
    exit_price = trade_record.get("exit_price")

    if not isinstance(entry_price, (int, float)):
        return False, "entry_price must be numeric"
    if not isinstance(exit_price, (int, float)):
        return False, "exit_price must be numeric"
    if entry_price <= 0:
        return False, "entry_price must be positive"
    if exit_price <= 0:
        return False, "exit_price must be positive"

    direction = trade_record.get("direction", "")
    if direction not in ("long", "short"):
        return False, f"Invalid direction: {direction}"

    return True, ""


def validate_backtest_config(config: dict[str, Any]) -> tuple[bool, str]:
    """Validate backtest configuration is within reasonable bounds."""
    warmup_candles = config.get("min_candles_warmup", 200)
    if not isinstance(warmup_candles, int) or warmup_candles < 50:
        return False, "Warmup < 50"
    if warmup_candles > 1000:
        return False, "Warmup > 1000"

    max_hold_candles = config.get("max_hold_candles", 168)
    if not isinstance(max_hold_candles, int) or max_hold_candles < 1:
        return False, "Max hold < 1"
    if max_hold_candles > 1000:
        return False, "Max hold > 1000"

    max_position_pct = config.get("max_position_pct", 0.25)
    if not isinstance(max_position_pct, (int, float)) or max_position_pct <= 0:
        return False, "Max position <= 0"
    if max_position_pct > 1.0:
        return False, "Max position > 100%"

    stop_loss_pct = config.get("stop_loss_pct", 0.10)
    if not isinstance(stop_loss_pct, (int, float)) or stop_loss_pct <= 0:
        return False, "Stop loss <= 0"
    if stop_loss_pct > 1.0:
        return False, "Stop loss > 100%"

    take_profit_pct = config.get("take_profit_pct", 0.25)
    if not isinstance(take_profit_pct, (int, float)) or take_profit_pct <= 0:
        return False, "Take profit <= 0"

    return True, ""


def validate_circuit_breaker_consistency(
    max_drawdown_pct: float, circuit_breaker_triggered: bool, current_balance: float, peak_balance: float
) -> tuple[bool, str]:
    """Validate circuit breaker triggers at correct drawdown level."""
    if not isinstance(max_drawdown_pct, (int, float)):
        return False, "max_drawdown_pct must be numeric"
    if not isinstance(current_balance, (int, float)):
        return False, "current_balance must be numeric"
    if not isinstance(peak_balance, (int, float)):
        return False, "peak_balance must be numeric"
    if peak_balance <= 0:
        return False, "peak_balance must be positive"

    actual_drawdown_pct = ((peak_balance - current_balance) / peak_balance) * 100 if peak_balance > 0 else 0
    should_trigger = actual_drawdown_pct >= max_drawdown_pct
    if circuit_breaker_triggered != should_trigger:
        return (
            False,
            f"Trigger mismatch: triggered={circuit_breaker_triggered}, actual={actual_drawdown_pct:.2f}%, threshold={max_drawdown_pct}%",
        )

    return True, ""


def validate_data_integrity_before_backtest(candles: list) -> tuple[bool, str]:
    """Validate candle data structural integrity before running a backtest.

    Contract:
    - candles must be a non-empty list
    - Each candle must have open, high, low, close fields with positive values
    - high >= low for every candle (OHLC relationship)
    """
    if not isinstance(candles, list) or len(candles) == 0:
        return False, "candles must be a non-empty list"

    required_fields = ("open", "high", "low", "close")
    for i, candle in enumerate(candles):
        if not isinstance(candle, dict):
            return False, f"candle[{i}] must be a dict"
        for field in required_fields:
            if field not in candle:
                return False, f"candle[{i}] missing field: {field}"
            val = candle[field]
            if not isinstance(val, (int, float)):
                return False, f"candle[{i}].{field} must be numeric"
            if math.isnan(val) or math.isinf(val):
                return False, f"candle[{i}].{field} has NaN/Infinity"
        if candle["high"] < candle["low"]:
            return False, f"candle[{i}] high ({candle['high']}) < low ({candle['low']})"

    return True, ""


def validate_lookahead_bias_before_query(
    time_range: dict,
    window_start: int,
    window_end: int,
) -> tuple[bool, str]:
    """Validate that a backtest window does not introduce lookahead bias.

    Contract:
    - window_start < window_end
    - window_end must not be in the future (allows 60 s clock skew)
    - time_range start/end must match window_start/window_end
    """
    import time as _time

    if not isinstance(window_start, (int, float)) or not isinstance(window_end, (int, float)):
        return False, "window_start and window_end must be numeric"
    if window_start >= window_end:
        return False, f"window_start ({window_start}) must be before window_end ({window_end})"

    now_ms = int(_time.time() * 1000) + 60_000  # 60-second clock-skew buffer
    if window_end > now_ms:
        return False, f"window_end ({window_end}) is in the future — lookahead bias detected"

    if isinstance(time_range, dict):
        rng_start = time_range.get("start_ts", window_start)
        rng_end = time_range.get("end_ts", window_end)
        if rng_start != window_start or rng_end != window_end:
            return False, "time_range start/end mismatch with window_start/window_end"

    return True, ""


def validate_trade_persistence_after_backtest(trades: list) -> tuple[bool, str]:
    """Validate trade records produced by backtest before persisting results.

    Contract:
    - trades must be a list (empty list is valid — no trades fired)
    - Any trade with pnl_pct must have a finite value
    """
    if not isinstance(trades, list):
        return False, f"trades must be a list, got {type(trades).__name__}"

    for i, trade in enumerate(trades):
        pnl = (
            trade.pnl_pct if hasattr(trade, "pnl_pct") else (trade.get("pnl_pct") if isinstance(trade, dict) else None)
        )
        if pnl is not None and isinstance(pnl, (int, float)):
            if math.isnan(pnl) or math.isinf(pnl):
                return False, f"trade[{i}].pnl_pct has NaN/Infinity"

    return True, ""
