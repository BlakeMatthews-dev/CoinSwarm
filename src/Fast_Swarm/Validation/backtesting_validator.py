"""
Backtesting Validation Module for CoinSwarm.

Validates that backtesting engine produces correct trade data and doesn't have lookahead bias.
"""

import math
from typing import Any, Dict, Tuple


class BacktestingValidationError(Exception):
    """Raised when backtesting validation fails."""
    pass


def validate_entry_before_exit(entry_timestamp: int, exit_timestamp: int) -> Tuple[bool, str]:
    """Validate entry timestamp is before exit timestamp."""
    if not isinstance(entry_timestamp, int) or not isinstance(exit_timestamp, int):
        return False, "Timestamps must be integers"
    if entry_timestamp < 0 or exit_timestamp < 0:
        return False, "Invalid timestamps"
    if entry_timestamp >= exit_timestamp:
        return False, "Entry must be before exit"
    return True, ""


def validate_pnl_calculation(entry_price: float, exit_price: float, direction: str, entry_size_usd: float, exit_size_usd: float) -> Tuple[bool, str]:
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


def validate_trade_consistency(trade_record: Dict[str, Any]) -> Tuple[bool, str]:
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


def validate_backtest_config(config: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate backtest configuration is within reasonable bounds."""
    warmup_candles = config.get("min_candles_warmup", 200)
    if not isinstance(warmup_candles, int) or warmup_candles < 50:
        return False, f"Warmup < 50"
    if warmup_candles > 1000:
        return False, f"Warmup > 1000"
    
    max_hold_candles = config.get("max_hold_candles", 168)
    if not isinstance(max_hold_candles, int) or max_hold_candles < 1:
        return False, f"Max hold < 1"
    if max_hold_candles > 1000:
        return False, f"Max hold > 1000"
    
    max_position_pct = config.get("max_position_pct", 0.25)
    if not isinstance(max_position_pct, (int, float)) or max_position_pct <= 0:
        return False, f"Max position <= 0"
    if max_position_pct > 1.0:
        return False, f"Max position > 100%"
    
    stop_loss_pct = config.get("stop_loss_pct", 0.10)
    if not isinstance(stop_loss_pct, (int, float)) or stop_loss_pct <= 0:
        return False, f"Stop loss <= 0"
    if stop_loss_pct > 1.0:
        return False, f"Stop loss > 100%"
    
    take_profit_pct = config.get("take_profit_pct", 0.25)
    if not isinstance(take_profit_pct, (int, float)) or take_profit_pct <= 0:
        return False, f"Take profit <= 0"
    
    return True, ""


def validate_circuit_breaker_consistency(max_drawdown_pct: float, circuit_breaker_triggered: bool, current_balance: float, peak_balance: float) -> Tuple[bool, str]:
    """Validate circuit breaker triggers at correct drawdown level."""
    if not isinstance(max_drawdown_pct, (int, float)):
        return False, f"max_drawdown_pct must be numeric"
    if not isinstance(current_balance, (int, float)):
        return False, f"current_balance must be numeric"
    if not isinstance(peak_balance, (int, float)):
        return False, f"peak_balance must be numeric"
    if peak_balance <= 0:
        return False, f"peak_balance must be positive"
    
    actual_drawdown_pct = ((peak_balance - current_balance) / peak_balance) * 100 if peak_balance > 0 else 0
    should_trigger = actual_drawdown_pct >= max_drawdown_pct
    if circuit_breaker_triggered != should_trigger:
        return False, f"Trigger mismatch: triggered={circuit_breaker_triggered}, actual={actual_drawdown_pct:.2f}%, threshold={max_drawdown_pct}%"
    
    return True, ""
