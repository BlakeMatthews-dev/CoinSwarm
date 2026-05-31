"""
Live Trading Safety Validator for CoinSwarm.

Pre-order checks that must all pass before any real-money order is placed.
All functions return (is_valid: bool, error_message: str) — caller decides
whether to abort, log, or alert. No exceptions are raised.
"""

import math
import os


class LiveTradingValidationError(Exception):
    """Raised by callers that treat any live-trading validation failure as fatal."""

    pass


# =============================================================================
# Constants
# =============================================================================

MAX_POSITION_PCT = 0.25  # Kelly cap: 25% of balance per position
MAX_CONCURRENT_POSITIONS = 5  # No more than 5 open positions across all symbols
MAX_DAILY_LOSS_PCT = 0.05  # Halt for the day if down 5%
MAX_PRICE_DEVIATION_PCT = 2.0  # Reject if limit price deviates > 2% from current
MAX_SLIPPAGE_PCT = 1.0  # Flag if fill is > 1% from requested price (legacy default)

# Regime-tiered slippage thresholds (Task 2.5).
# crash/bear allow wider fills; stable/bull are tighter.
_REGIME_SLIPPAGE_PCT: dict[str, float] = {
    "stable": 0.15,
    "bull": 0.15,
    "neutral": 0.25,
    "bear": 0.50,
    "crash": 0.50,
}
_DEFAULT_SLIPPAGE_PCT = 0.25


def get_regime_slippage_threshold(regime: str) -> float:
    """Return the slippage tolerance (%) for a given regime label."""
    return _REGIME_SLIPPAGE_PCT.get(regime.lower() if isinstance(regime, str) else "", _DEFAULT_SLIPPAGE_PCT)


# Position-cap escalator defaults (Task 3.4).
# Override via env: LIVE_POSITION_CAP_USD_DAY1 / WEEK1 / MONTH1.
_CAP_DAY1_DEFAULT = 50.0    # First 24h
_CAP_WEEK1_DEFAULT = 100.0  # 24h - 7 days
_CAP_MONTH1_DEFAULT = 500.0  # 7 days - 30 days
_CAP_FULL_DEFAULT = 500.0   # > 30 days (RISK-1 standard)

_SECS_PER_DAY = 86400


def get_live_position_cap_usd(live_started_at: float) -> float:
    """
    Return the per-trade notional cap based on how long live trading has been running.

    Tiers (overridable via env vars):
      Day-1 (< 24h):   LIVE_POSITION_CAP_USD_DAY1  (default $50)
      Week-1 (< 7d):   LIVE_POSITION_CAP_USD_WEEK1  (default $100)
      Month-1 (< 30d): LIVE_POSITION_CAP_USD_MONTH1 (default $500)
      Full:             LIVE_POSITION_CAP_USD_MONTH1 (same as month1)

    Args:
        live_started_at: Unix timestamp (seconds) when live trading first started.
    """
    import time

    elapsed_days = (time.time() - live_started_at) / _SECS_PER_DAY

    if elapsed_days < 1.0:
        return float(os.environ.get("LIVE_POSITION_CAP_USD_DAY1", str(_CAP_DAY1_DEFAULT)))
    if elapsed_days < 7.0:
        return float(os.environ.get("LIVE_POSITION_CAP_USD_WEEK1", str(_CAP_WEEK1_DEFAULT)))
    return float(os.environ.get("LIVE_POSITION_CAP_USD_MONTH1", str(_CAP_MONTH1_DEFAULT)))


MIN_ORDER_SIZE_USD = 10.0  # Minimum order in USD (exchange floor)
# RISK-1: absolute per-trade ceiling regardless of Kelly fraction or account size.
# Override via env var MAX_NOTIONAL_USD_PER_TRADE. Not runtime-mutable.
MAX_NOTIONAL_USD_PER_TRADE: float = float(os.environ.get("MAX_NOTIONAL_USD_PER_TRADE", "500"))

ALLOWED_SYMBOLS = {
    "BTC-USDT",
    "BTC-USD",
    "BTCUSDT",
    "ETH-USDT",
    "ETH-USD",
    "ETHUSDT",
    "SOL-USDT",
    "SOL-USD",
    "SOLUSDT",
    "BNB-USDT",
    "BNB-USD",
    "BNBUSDT",
    "XRP-USDT",
    "XRP-USD",
    "XRPUSDT",
    "ADA-USDT",
    "ADA-USD",
    "ADAUSDT",
    "AVAX-USDT",
    "AVAX-USD",
    "AVAXUSDT",
    "DOGE-USDT",
    "DOGE-USD",
    "DOGEUSDT",
}


# =============================================================================
# Pre-order validators
# =============================================================================


def validate_account_balance(
    available_balance_usd: float,
    order_size_usd: float,
    *,
    min_order_size_usd: float = MIN_ORDER_SIZE_USD,
) -> tuple[bool, str]:
    """
    Ensure the account has enough free balance to cover the order.

    Args:
        available_balance_usd: Free USD on the exchange.
        order_size_usd: Intended order value in USD.
        min_order_size_usd: Minimum acceptable order size in USD. Defaults
            to MIN_ORDER_SIZE_USD ($10) as a cross-exchange floor; live
            callers should pass the per-symbol value from the exchange's
            instrument metadata cache (see EXEC-9).

    Returns:
        (is_valid, error_message)
    """
    if not isinstance(available_balance_usd, (int, float)) or not isinstance(order_size_usd, (int, float)):
        return False, "Balance and order size must be numeric"

    if math.isnan(available_balance_usd) or math.isinf(available_balance_usd):
        return False, f"Available balance is not finite: {available_balance_usd}"

    if math.isnan(order_size_usd) or math.isinf(order_size_usd):
        return False, f"Order size is not finite: {order_size_usd}"

    if available_balance_usd < 0:
        return False, f"Available balance is negative: {available_balance_usd:.2f}"

    if order_size_usd < min_order_size_usd:
        return False, f"Order size ${order_size_usd:.2f} below minimum ${min_order_size_usd:.2f}"

    if order_size_usd > available_balance_usd:
        return False, (f"Insufficient balance: need ${order_size_usd:.2f}, have ${available_balance_usd:.2f}")

    return True, ""


def validate_position_size(
    order_size_usd: float,
    total_balance_usd: float,
    max_position_pct: float = MAX_POSITION_PCT,
) -> tuple[bool, str, float]:
    """
    Enforce Kelly cap: position must not exceed max_position_pct of balance.

    Returns the capped size as the third element so callers can adjust.

    Args:
        order_size_usd: Requested order value in USD.
        total_balance_usd: Total account balance (not just free).
        max_position_pct: Maximum fraction of balance per position (default 25%).

    Returns:
        (is_valid, error_message, adjusted_size_usd)
    """
    if not isinstance(order_size_usd, (int, float)) or not isinstance(total_balance_usd, (int, float)):
        return False, "Size and balance must be numeric", 0.0

    if math.isnan(order_size_usd) or math.isinf(order_size_usd):
        return False, f"Order size is not finite: {order_size_usd}", 0.0

    if total_balance_usd <= 0:
        return False, f"Total balance must be positive, got {total_balance_usd:.2f}", 0.0

    if not (0 < max_position_pct <= 1.0):
        return False, f"max_position_pct must be in (0, 1], got {max_position_pct}", 0.0

    cap_usd = total_balance_usd * max_position_pct
    if order_size_usd > cap_usd:
        return (
            True,
            f"Position size capped from ${order_size_usd:.2f} to ${cap_usd:.2f} ({max_position_pct * 100:.0f}% cap)",
            cap_usd,
        )

    return True, "", order_size_usd


def validate_daily_loss_limit(
    session_pnl_usd: float,
    total_balance_usd: float,
    max_daily_loss_pct: float = MAX_DAILY_LOSS_PCT,
) -> tuple[bool, str]:
    """
    Halt new entries if cumulative daily loss exceeds the threshold.

    Args:
        session_pnl_usd: Realised P&L for the current trading day (negative = loss).
        total_balance_usd: Account balance at start of day (for % calculation).
        max_daily_loss_pct: Fraction of balance allowed to lose before halt (default 5%).

    Returns:
        (is_valid, error_message)
    """
    if not isinstance(session_pnl_usd, (int, float)) or not isinstance(total_balance_usd, (int, float)):
        return False, "P&L and balance must be numeric"

    if math.isnan(session_pnl_usd) or math.isinf(session_pnl_usd):
        return False, f"Session P&L is not finite: {session_pnl_usd}"

    if total_balance_usd <= 0:
        return False, f"Total balance must be positive, got {total_balance_usd:.2f}"

    if not (0 < max_daily_loss_pct <= 1.0):
        return False, f"max_daily_loss_pct must be in (0, 1], got {max_daily_loss_pct}"

    loss_pct = -session_pnl_usd / total_balance_usd  # positive when losing
    if loss_pct >= max_daily_loss_pct:
        return False, (
            f"Daily loss limit reached: down {loss_pct * 100:.2f}% "
            f"(limit {max_daily_loss_pct * 100:.0f}%). No new entries until tomorrow."
        )

    return True, ""


def validate_symbol_allowed(
    symbol: str,
    allowed: set[str] | None = None,
) -> tuple[bool, str]:
    """
    Reject orders for symbols outside the approved set.

    Args:
        symbol: Symbol in internal format, e.g. "BTC-USDT".
        allowed: Explicit allowlist; defaults to ALLOWED_SYMBOLS.

    Returns:
        (is_valid, error_message)
    """
    if not isinstance(symbol, str) or not symbol:
        return False, "Symbol must be a non-empty string"

    allowlist = allowed if allowed is not None else ALLOWED_SYMBOLS
    if symbol not in allowlist:
        return False, f"Symbol '{symbol}' not in approved list: {sorted(allowlist)}"

    return True, ""


def validate_order_price_sanity(
    limit_price: float,
    current_price: float,
    max_deviation_pct: float = MAX_PRICE_DEVIATION_PCT,
) -> tuple[bool, str]:
    """
    Reject limit orders where the price is too far from the current market price.

    Catches stale candle data, miscalculations, and obvious fat-finger errors.

    Args:
        limit_price: The price to send on the limit order.
        current_price: Current mid/last price from the exchange.
        max_deviation_pct: Maximum % deviation allowed (default 2%).

    Returns:
        (is_valid, error_message)
    """
    if not isinstance(limit_price, (int, float)) or not isinstance(current_price, (int, float)):
        return False, "Prices must be numeric"

    if math.isnan(limit_price) or math.isinf(limit_price):
        return False, f"Limit price is not finite: {limit_price}"

    if math.isnan(current_price) or math.isinf(current_price):
        return False, f"Current price is not finite: {current_price}"

    if limit_price <= 0:
        return False, f"Limit price must be positive, got {limit_price}"

    if current_price <= 0:
        return False, f"Current price must be positive, got {current_price}"

    deviation_pct = abs(limit_price - current_price) / current_price * 100
    if deviation_pct > max_deviation_pct:
        return False, (
            f"Limit price ${limit_price:.2f} deviates {deviation_pct:.2f}% "
            f"from current ${current_price:.2f} (max {max_deviation_pct:.1f}%)"
        )

    return True, ""


def validate_concurrent_positions(
    open_positions_count: int,
    max_concurrent: int = MAX_CONCURRENT_POSITIONS,
) -> tuple[bool, str]:
    """
    Prevent opening a new position when already at the concurrent position limit.

    Args:
        open_positions_count: Number of currently open positions.
        max_concurrent: Maximum positions allowed simultaneously (default 5).

    Returns:
        (is_valid, error_message)
    """
    if not isinstance(open_positions_count, int) or not isinstance(max_concurrent, int):
        return False, "Position counts must be integers"

    if open_positions_count < 0:
        return False, f"open_positions_count must be >= 0, got {open_positions_count}"

    if max_concurrent <= 0:
        return False, f"max_concurrent must be > 0, got {max_concurrent}"

    if open_positions_count >= max_concurrent:
        return False, (
            f"At concurrent position limit: {open_positions_count}/{max_concurrent}. "
            "Close an existing position before opening a new one."
        )

    return True, ""


def validate_max_notional(
    notional_usd: float,
    cap_usd: float,
) -> tuple[bool, str]:
    """
    RISK-1: Reject any order whose notional value exceeds the absolute cap.

    Called AFTER validate_position_size so it sees the Kelly-clamped value.
    A zero or negative cap is treated as a misconfiguration and always fails.

    Args:
        notional_usd: Post-Kelly order size in USD.
        cap_usd: Absolute ceiling in USD (typically MAX_NOTIONAL_USD_PER_TRADE).

    Returns:
        (is_valid, error_message)
    """
    if not isinstance(notional_usd, (int, float)):
        return False, "Notional must be numeric"

    if not isinstance(cap_usd, (int, float)):
        return False, "Cap must be numeric"

    if math.isnan(notional_usd) or math.isinf(notional_usd):
        return False, f"Notional is not finite: {notional_usd}"

    if cap_usd <= 0:
        return False, f"Max-notional cap must be positive, got {cap_usd}"

    if notional_usd < 0:
        return False, f"Notional must be non-negative, got {notional_usd:.2f}"

    if notional_usd > cap_usd:
        return False, (
            f"Order notional ${notional_usd:.2f} exceeds max notional cap ${cap_usd:.2f}"
        )

    return True, ""


# =============================================================================
# Post-fill validator
# =============================================================================


def validate_slippage(
    fill_price: float,
    requested_price: float,
    max_slippage_pct: float = MAX_SLIPPAGE_PCT,
    regime: str | None = None,
) -> tuple[bool, str]:
    """
    Flag excessive slippage on a confirmed fill.

    This is a warning-level check — the trade has already executed.
    Callers should log or alert but not reverse the fill.

    If regime is provided, uses the regime-tiered threshold from
    get_regime_slippage_threshold() and ignores max_slippage_pct.

    Args:
        fill_price: Actual fill price from the exchange.
        requested_price: The limit price that was submitted.
        max_slippage_pct: Threshold above which slippage is flagged (default 1%).
        regime: Optional regime label; when set, overrides max_slippage_pct.

    Returns:
        (is_within_tolerance, warning_message)
    """
    if regime is not None:
        max_slippage_pct = get_regime_slippage_threshold(regime)
    if not isinstance(fill_price, (int, float)) or not isinstance(requested_price, (int, float)):
        return False, "Prices must be numeric"

    if math.isnan(fill_price) or math.isinf(fill_price):
        return False, f"Fill price is not finite: {fill_price}"

    if math.isnan(requested_price) or math.isinf(requested_price):
        return False, f"Requested price is not finite: {requested_price}"

    if requested_price <= 0:
        return False, f"Requested price must be positive, got {requested_price}"

    if fill_price <= 0:
        return False, f"Fill price must be positive, got {fill_price}"

    slippage_pct = abs(fill_price - requested_price) / requested_price * 100
    if slippage_pct > max_slippage_pct:
        return False, (
            f"Slippage {slippage_pct:.3f}% exceeds tolerance {max_slippage_pct:.1f}%: "
            f"requested ${requested_price:.2f}, filled ${fill_price:.2f}"
        )

    return True, ""


# =============================================================================
# Composite pre-order gate
# =============================================================================


def validate_pre_order(
    symbol: str,
    order_size_usd: float,
    limit_price: float,
    current_price: float,
    available_balance_usd: float,
    total_balance_usd: float,
    open_positions_count: int,
    session_pnl_usd: float,
    *,
    max_position_pct: float = MAX_POSITION_PCT,
    max_concurrent: int = MAX_CONCURRENT_POSITIONS,
    max_daily_loss_pct: float = MAX_DAILY_LOSS_PCT,
    max_price_deviation_pct: float = MAX_PRICE_DEVIATION_PCT,
    allowed_symbols: set[str] | None = None,
    min_order_size_usd: float = MIN_ORDER_SIZE_USD,
    max_notional_usd: float = MAX_NOTIONAL_USD_PER_TRADE,
) -> tuple[bool, list[str], float]:
    """
    Run all pre-order safety checks in one call.

    Returns the capped order size so the caller can use the adjusted value
    without re-computing it.

    Args:
        symbol: Trading symbol.
        order_size_usd: Requested order value in USD.
        limit_price: Intended limit price.
        current_price: Current market price.
        available_balance_usd: Free USD balance.
        total_balance_usd: Total account balance.
        open_positions_count: Number of currently open positions.
        session_pnl_usd: Cumulative day P&L (negative = loss).
        max_position_pct: Kelly cap fraction.
        max_concurrent: Max simultaneous positions.
        max_daily_loss_pct: Daily halt threshold.
        max_price_deviation_pct: Stale-price rejection threshold.
        allowed_symbols: Override for the approved symbol set.
        max_notional_usd: Absolute per-trade ceiling in USD (RISK-1).

    Returns:
        (all_passed: bool, errors: list[str], adjusted_size_usd: float)
        adjusted_size_usd is 0.0 when all_passed is False.
    """
    errors: list[str] = []
    adjusted_size = order_size_usd

    # Position size check runs first to capture capped value for balance check
    pos_ok, pos_msg, adjusted_size = validate_position_size(order_size_usd, total_balance_usd, max_position_pct)
    if not pos_ok:
        errors.append(pos_msg)
        adjusted_size = 0.0

    # RISK-1: absolute notional cap fires on the post-Kelly adjusted_size
    if pos_ok:
        notional_ok, notional_msg = validate_max_notional(adjusted_size, max_notional_usd)
        if not notional_ok:
            errors.append(notional_msg)
            adjusted_size = 0.0

    checks = [
        validate_symbol_allowed(symbol, allowed_symbols),
        validate_daily_loss_limit(session_pnl_usd, total_balance_usd, max_daily_loss_pct),
        validate_concurrent_positions(open_positions_count, max_concurrent),
        validate_order_price_sanity(limit_price, current_price, max_price_deviation_pct),
    ]

    if pos_ok and adjusted_size > 0:
        checks.append(
            validate_account_balance(
                available_balance_usd,
                adjusted_size,
                min_order_size_usd=min_order_size_usd,
            )
        )

    for ok, msg in checks:
        if not ok:
            errors.append(msg)

    if errors:
        return False, errors, 0.0

    return True, [], adjusted_size
