"""
Live-trading safety gates (feature-flagged, default OFF).

These gate the live execution path toward a conservative real-money canary
(e.g. BTC longs only on crypto.com). Each is an env flag, default OFF, so the
live path behaves exactly as before unless explicitly enabled at deploy time.
Precedent: HIVEMIND_ENABLED, ASSET_SELECTION_ENABLED, COMMITTEE_ENABLED.

Gates:
  - LONG_ONLY            : block short entries (the canary trades longs only).
  - LIVE_POSITION_CAP_ESCALATOR_ENABLED : apply the time-tiered per-trade
                           notional cap (validator.get_live_position_cap_usd)
                           so the ceiling grows with live-trading age.
  - LIVE_REQUIRE_POSITIVE_ALPHA : only let agents with demonstrated positive
                           backtested alpha (after costs) open live positions.
"""

import os

_TRUE = ("true", "1", "yes", "on")


def long_only_enabled() -> bool:
    """Whether shorts are blocked on the live path. Default OFF."""
    return os.getenv("LONG_ONLY", "false").lower() in _TRUE


def position_cap_escalator_enabled() -> bool:
    """Whether the time-tiered per-trade notional cap is applied. Default OFF."""
    return os.getenv("LIVE_POSITION_CAP_ESCALATOR_ENABLED", "false").lower() in _TRUE


def require_positive_alpha_enabled() -> bool:
    """Whether live enrollment requires positive backtested alpha. Default OFF."""
    return os.getenv("LIVE_REQUIRE_POSITIVE_ALPHA", "false").lower() in _TRUE


def is_short_signal(signal: str) -> bool:
    """True for entry signals that would open a short position."""
    return isinstance(signal, str) and signal.lower() in ("sell", "short")


def min_alpha_pct() -> float:
    """Minimum mean backtested alpha %% per regime to count as a pass.

    Default 0.0 (must strictly beat buy&hold). Override via LIVE_MIN_ALPHA_PCT.
    """
    try:
        return float(os.getenv("LIVE_MIN_ALPHA_PCT", "0.0"))
    except (TypeError, ValueError):
        return 0.0


def min_alpha_regimes() -> int:
    """How many distinct regimes must show positive alpha to clear the bar.

    Default 2 (proven in 2+ market regimes, not a single-regime fluke / inflated
    overall-fitness autopass). Override via LIVE_MIN_ALPHA_REGIMES.
    """
    try:
        return int(os.getenv("LIVE_MIN_ALPHA_REGIMES", "2"))
    except (TypeError, ValueError):
        return 2


def min_sortino() -> float:
    """Minimum absolute Sortino an agent must clear to graduate / trade live.

    The canary bar is absolute risk-adjusted return (Sortino), NOT alpha-vs-HODL
    -- you can't beat HODL by actively trading a rising asset, so judge the agent
    as a trader. Default 0.5 (EDD-realistic floor; >3 suggests overfitting).
    Override via LIVE_MIN_SORTINO.
    """
    try:
        return float(os.getenv("LIVE_MIN_SORTINO", "0.5"))
    except (TypeError, ValueError):
        return 0.5


def passes_sortino_gate(sortino: float | None, floor: float | None = None) -> bool:
    """Whether an agent's Sortino clears the absolute risk-adjusted bar.

    None (no data) FAILS. floor defaults to min_sortino(). Pure.
    """
    if sortino is None:
        return False
    threshold = min_sortino() if floor is None else floor
    return sortino >= threshold


def passes_multi_regime_alpha(
    regime_alphas: dict[str, float] | None,
    min_alpha: float | None = None,
    min_regimes: int | None = None,
) -> bool:
    """Whether an agent shows positive alpha across enough regimes.

    The bar (replacing the broken overall_fitness>=40 autopass): the agent must
    have mean alpha > ``min_alpha`` (default min_alpha_pct(), i.e. 0.0) in at
    least ``min_regimes`` (default min_alpha_regimes(), i.e. 2) DISTINCT regimes.
    Conservative: empty/None data FAILS (unproven agents never pass). Pure -- the
    per-regime alpha lookup lives in the service (backtest_service.btc_regime_alphas).
    """
    if not regime_alphas:
        return False
    threshold = min_alpha_pct() if min_alpha is None else min_alpha
    need = min_alpha_regimes() if min_regimes is None else min_regimes
    positive = sum(1 for a in regime_alphas.values() if a is not None and a > threshold)
    return positive >= need
