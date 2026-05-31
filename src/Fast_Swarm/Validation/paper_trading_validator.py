"""
Paper Trading Safety Module for CoinSwarm.

Validates critical safety checks before paper trading execution.
"""

import math


class PaperTradingValidationError(Exception):
    """Raised when paper trading safety check fails."""

    pass


# =============================================================================
# Validation Functions
# =============================================================================


def validate_sl_tp_inversion(sl_pct: float, tp_pct: float) -> tuple[bool, str]:
    """
    Validate stop-loss and take-profit don't create guaranteed loss.

    Spec: TP must be greater than SL to prevent guaranteed loss on open.

    Args:
        sl_pct: Stop-loss percentage (positive)
        tp_pct: Take-profit percentage (positive)

    Returns:
        Tuple of (is_valid, error_message)
    """
    # Check values are numeric
    if not isinstance(sl_pct, (int, float)):
        return False, f"SL must be numeric, got {type(sl_pct).__name__}"

    if not isinstance(tp_pct, (int, float)):
        return False, f"TP must be numeric, got {type(tp_pct).__name__}"

    # Check values are positive
    if sl_pct <= 0:
        return False, f"SL must be positive, got: {sl_pct}"

    if tp_pct <= 0:
        return False, f"TP must be positive, got: {tp_pct}"

    # CRITICAL: TP must be greater than SL
    if tp_pct <= sl_pct:
        return False, f"TP ({tp_pct}%) must be greater than SL ({sl_pct}%) - guaranteed loss"

    return True, ""


def validate_kelly_fraction(kelly_fraction: float, balance: float) -> tuple[bool, str, float]:
    """
    Validate Kelly fraction doesn't over-leverage account.

    Spec: Kelly is risk_tolerance (0.1–1.0) applied to per-agent budget.
    Full budget deployment is valid; cap enforces no over-allocation.

    Args:
        kelly_fraction: Kelly fraction [0, 1]
        balance: Account balance

    Returns:
        Tuple of (is_valid, error_message, adjusted_kelly)
    """
    if not isinstance(kelly_fraction, (int, float)):
        return False, f"Kelly must be numeric, got {type(kelly_fraction).__name__}", 0.0

    if math.isnan(kelly_fraction) or math.isinf(kelly_fraction):
        return False, "Kelly has NaN/Infinity", 0.0

    if kelly_fraction < 0 or kelly_fraction > 1:
        return False, f"Kelly out of bounds [0, 1]: {kelly_fraction}", 0.0

    MAX_KELLY = 1.0
    adjusted_kelly = min(kelly_fraction, MAX_KELLY)

    if adjusted_kelly != kelly_fraction:
        return True, f"Kelly capped from {kelly_fraction} to {adjusted_kelly}", adjusted_kelly

    return True, "", adjusted_kelly


def validate_circuit_breaker_threshold(max_drawdown_pct: float) -> tuple[bool, str]:
    """
    Validate circuit breaker threshold is reasonable.

    Spec: Circuit breaker should trigger between 15-30% drawdown.

    Args:
        max_drawdown_pct: Maximum allowed drawdown percentage

    Returns:
        Tuple of (is_valid, error_message)
    """
    if not isinstance(max_drawdown_pct, (int, float)):
        return False, "Max drawdown must be numeric"

    if max_drawdown_pct <= 0 or max_drawdown_pct > 50:
        return False, f"Max drawdown out of bounds [0, 50]: {max_drawdown_pct}"

    if max_drawdown_pct < 15:
        return False, f"Max drawdown {max_drawdown_pct}% too strict (< 15%)"

    if max_drawdown_pct > 30:
        return False, f"Max drawdown {max_drawdown_pct}% too loose (> 30%)"

    return True, ""


def validate_fallback_exit_conflicts(
    pattern_exit_tp: float, pattern_exit_sl: float, fallback_tp: float, fallback_sl: float
) -> tuple[bool, str]:
    """
    Validate fallback exits don't conflict with pattern exits.

    Spec: Fallback exits should not prematurely close positions that would
    profit more per pattern conditions.

    Args:
        pattern_exit_tp: Pattern's take profit threshold
        pattern_exit_sl: Pattern's stop loss threshold
        fallback_tp: Fallback take profit threshold
        fallback_sl: Fallback stop loss threshold

    Returns:
        Tuple of (is_valid, error_message)
    """
    # If pattern has higher TP than fallback, fallback may close too early
    if pattern_exit_tp > 0 and fallback_tp > 0 and fallback_tp < pattern_exit_tp:
        return False, f"Fallback TP ({fallback_tp}%) closes before pattern TP ({pattern_exit_tp}%)"

    # If pattern has LOOSER SL (closes earlier) than fallback, fallback may close too early
    if pattern_exit_sl > 0 and fallback_sl > 0 and fallback_sl < pattern_exit_sl:
        return False, f"Fallback SL ({fallback_sl}%) closes before pattern SL ({pattern_exit_sl}%)"

    return True, ""


def validate_paper_trading_startup(
    agent_id: str, fitness_score: float, min_fitness: float, min_windows: int
) -> tuple[bool, str]:
    """
    Validate agent meets minimum requirements for paper trading.

    Spec: Agent must have minimum fitness and backtest windows.

    Args:
        agent_id: Agent ID for logging
        fitness_score: Agent's fitness score
        min_fitness: Minimum fitness to start paper trading
        min_windows: Minimum backtest windows tested

    Returns:
        Tuple of (is_valid, error_message)
    """
    if fitness_score < min_fitness:
        return False, f"Agent {agent_id} fitness {fitness_score} below minimum {min_fitness}"

    # Note: min_windows would need to be passed from agent data
    # This is a placeholder for the spec

    return True, ""
