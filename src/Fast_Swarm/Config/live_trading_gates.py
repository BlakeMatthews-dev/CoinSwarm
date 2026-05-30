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
    """Minimum mean backtested alpha %% an agent must clear to trade live.

    Default 0.0 (must strictly beat buy&hold). Override via LIVE_MIN_ALPHA_PCT.
    """
    try:
        return float(os.getenv("LIVE_MIN_ALPHA_PCT", "0.0"))
    except (TypeError, ValueError):
        return 0.0


def passes_alpha_gate(mean_alpha: float | None, min_alpha: float | None = None) -> bool:
    """Whether an agent's mean symbol alpha clears the enrollment bar.

    Conservative: ``None`` (no backtested-alpha data for the symbol) FAILS, so an
    unproven agent is never enrolled live. ``min_alpha`` defaults to
    ``min_alpha_pct()``. Pure — the DB lookup lives in the service.
    """
    if mean_alpha is None:
        return False
    threshold = min_alpha_pct() if min_alpha is None else min_alpha
    return mean_alpha > threshold
