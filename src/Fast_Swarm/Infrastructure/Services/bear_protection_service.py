"""Bear Protection Service.

Provides:
- BearProtectionHysteresisService: pure function that applies hysteresis to a
  list of RegimeObservation rows and returns the current sticky RegimeState.
- Regime, RegimeConfig, RegimeState: shared dataclasses used across the stack.

Hysteresis rules (in priority order):
  1. Latest observation AGGRESSIVE -> AGGRESSIVE (instant, high-confidence uptrend).
  2. Latest observation DEFENSIVE -> DEFENSIVE (instant, high-confidence downtrend onset).
  3. Latest observation NEUTRAL AND prior is DEFENSIVE:
     - Any observation within the cooldown window is DEFENSIVE -> stay DEFENSIVE.
     - No DEFENSIVE in window -> transition to NEUTRAL.
  4. Latest observation NEUTRAL AND prior is AGGRESSIVE -> NEUTRAL.
     AGGRESSIVE is a one-shot deployment signal; no cooldown on exit.
  5. Default -> NEUTRAL.

The actual derivative thresholds that produce DEFENSIVE/AGGRESSIVE/NEUTRAL
observations live in RegimeDetectionService (_classify_bear_protection).
This service consumes those pre-computed labels - it does not re-compute
derivatives.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class Regime(Enum):
    """Market regime states."""

    DEFENSIVE = "DEFENSIVE"
    NEUTRAL = "NEUTRAL"
    AGGRESSIVE = "AGGRESSIVE"


@dataclass
class RegimeConfig:
    """Position limits and hysteresis config by regime."""

    defensive_max: float = 0.0
    neutral_max: float = 0.65
    aggressive_max: float = 0.90

    # Thresholds mirrored in RegimeDetectionService._classify_bear_protection.
    # Kept here as documentation; BearProtectionHysteresisService does not use them.
    exit_acc_threshold: float = -1.5
    exit_adx_jerk_threshold: float = -0.5
    entry_vel_threshold: float = -0.5
    entry_acc_threshold: float = 1.5
    defensive_tf_confirm: int = 2
    aggressive_tf_confirm: int = 1

    # Cooldown: DEFENSIVE only exits to NEUTRAL after this many minutes of
    # continuous NEUTRAL signal (no DEFENSIVE in the window). AGGRESSIVE
    # always overrides immediately, so this applies only to NEUTRAL exit path.
    # Env override: BEAR_DEFENSIVE_COOLDOWN_MINUTES
    defensive_cooldown_minutes: int = 240  # 4 hours


@dataclass
class RegimeState:
    """Current sticky regime and resulting position limit."""

    regime: Regime
    max_position: float
    triggered_by: str
    since: datetime


class BearProtectionHysteresisService:
    """Pure-function hysteresis wrapper around RegimeDetectionService output.

    Consumes a list of RegimeObservation rows (ordered oldest to newest) and
    the previously persisted RegimeState, and returns the new sticky RegimeState.

    No I/O, no derivative computation, no mutable state.
    """

    def apply(
        self,
        observations: Sequence[Any],
        prior_state: RegimeState | None,
        now: datetime,
        config: RegimeConfig | None = None,
    ) -> RegimeState:
        cfg = config or RegimeConfig()

        # Default: NEUTRAL when nothing is known.
        if not observations:
            return self._make_state(Regime.NEUTRAL, now, "no_observations", cfg)

        latest = observations[-1]
        latest_bp: str = (
            latest.bear_protection
            if hasattr(latest, "bear_protection")
            else latest.get("bear_protection", "NEUTRAL")
            if hasattr(latest, "get")
            else "NEUTRAL"
        )

        # Rule 1: AGGRESSIVE overrides everything instantly.
        if latest_bp == "AGGRESSIVE":
            since = getattr(latest, "observed_at", now)
            if prior_state is None or prior_state.regime != Regime.AGGRESSIVE:
                logger.info(
                    "REGIME CHANGE: %s -> AGGRESSIVE (high-confidence uptrend signal)",
                    prior_state.regime.value if prior_state else "NONE",
                )
            return self._make_state(Regime.AGGRESSIVE, since, "aggressive_signal", cfg)

        # Rule 2: DEFENSIVE fires instantly.
        if latest_bp == "DEFENSIVE":
            since = getattr(latest, "observed_at", now)
            if prior_state is None or prior_state.regime != Regime.DEFENSIVE:
                logger.info(
                    "REGIME CHANGE: %s -> DEFENSIVE (high-confidence downtrend signal)",
                    prior_state.regime.value if prior_state else "NONE",
                )
            return self._make_state(Regime.DEFENSIVE, since, "defensive_signal", cfg)

        # Latest is NEUTRAL from here on.

        # Rule 3: sticky DEFENSIVE requires cooldown before exiting.
        if prior_state is not None and prior_state.regime == Regime.DEFENSIVE:
            cooldown = timedelta(minutes=cfg.defensive_cooldown_minutes)
            window_start = now - cooldown

            def _bp(o: Any) -> str:
                if hasattr(o, "bear_protection"):
                    return str(o.bear_protection)
                if hasattr(o, "get"):
                    return str(o.get("bear_protection", ""))
                return ""

            def _at(o: Any) -> datetime:
                return o.observed_at if hasattr(o, "observed_at") else now

            has_defensive_in_window = any(_bp(o) == "DEFENSIVE" and _at(o) >= window_start for o in observations)
            if has_defensive_in_window:
                return self._make_state(Regime.DEFENSIVE, prior_state.since, "defensive_cooldown", cfg)
            logger.info(
                "REGIME CHANGE: DEFENSIVE -> NEUTRAL (cooldown elapsed, %.0f min window clear)",
                cfg.defensive_cooldown_minutes,
            )
            return self._make_state(Regime.NEUTRAL, now, "defensive_cooldown_elapsed", cfg)

        # Rule 4: NEUTRAL exits AGGRESSIVE immediately (one-shot signal).
        if prior_state is not None and prior_state.regime == Regime.AGGRESSIVE:
            logger.info("REGIME CHANGE: AGGRESSIVE -> NEUTRAL")
            return self._make_state(Regime.NEUTRAL, now, "aggressive_cleared", cfg)

        # Rule 5: default NEUTRAL.
        since = prior_state.since if prior_state and prior_state.regime == Regime.NEUTRAL else now
        return self._make_state(Regime.NEUTRAL, since, "neutral", cfg)

    @staticmethod
    def _make_state(regime: Regime, since: datetime, triggered_by: str, cfg: RegimeConfig) -> RegimeState:
        max_pos = {
            Regime.DEFENSIVE: cfg.defensive_max,
            Regime.AGGRESSIVE: cfg.aggressive_max,
            Regime.NEUTRAL: cfg.neutral_max,
        }[regime]
        return RegimeState(regime=regime, max_position=max_pos, triggered_by=triggered_by, since=since)


# ---------------------------------------------------------------------------
# MarketState kept for backward compatibility with scripts/ that still use it.
# Not used by production trading loops after the BearStateService migration.
# ---------------------------------------------------------------------------


@dataclass
class MarketState:
    """Per-symbol market state from motion derivatives (legacy, used by scripts)."""

    time: datetime
    symbol: str

    tf_1h_vel: float | None = None
    tf_1h_acc: float | None = None
    tf_1h_adx_jerk: float | None = None

    tf_4h_vel: float | None = None
    tf_4h_acc: float | None = None
    tf_4h_adx_jerk: float | None = None

    tf_1d_vel: float | None = None
    tf_1d_acc: float | None = None
    tf_1d_adx_jerk: float | None = None
