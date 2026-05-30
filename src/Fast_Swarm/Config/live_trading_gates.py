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
