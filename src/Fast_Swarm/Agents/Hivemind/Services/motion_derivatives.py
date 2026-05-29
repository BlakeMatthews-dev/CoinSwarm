"""
Motion derivatives + roster swap trigger system.

coach-system-design.md:348-450

Applies calculus to candle/indicator streams to detect regime shifts early.

Three derivatives (applied to any scalar time series):
  velocity     = C0 - C1                    (2 candles — "how fast?")
  acceleration = C0 - 2·C1 + C2            (3 candles — "speeding up?")
  jerk         = C0 - 3·C1 + 3·C2 - C3    (4 candles — "is acceleration changing?")

Key insight: jerk threshold is intentionally very low (default 0.5%).
In stable markets, jerk is small because acceleration changes smoothly.
ANY significant jerk is suspicious — it signals that the rate of momentum
change itself is changing, which leads price by 1-2 candles.

Accel-Jerk divergence (the big signal):
  accel > 0, jerk > 0  → trend strengthening (stay in)
  accel > 0, jerk < 0  → trend WEAKENING   (watch — leading reversal indicator)
  accel < 0, jerk < 0  → reversal strengthening (exit)
  accel < 0, jerk > 0  → reversal weakening (bottom forming?)

Five roster swap triggers (coach-system-design.md:419-430):
  1. Jerk threshold exceeded on any indicator
  2. Accel-jerk divergence on any indicator
  3. Cross-indicator divergences (≥ 2 indicators disagree on velocity direction)
  4. Composite regime shift score above threshold
  5. Time-based fallback (every max_review_interval candles)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

# Default thresholds (coach-system-design.md:432-438)
DEFAULT_VELOCITY_THRESHOLD: float = 0.03  # 3%  — high, common signals
DEFAULT_ACCELERATION_THRESHOLD: float = 0.015  # 1.5% — medium, less frequent
DEFAULT_JERK_THRESHOLD: float = 0.005  # 0.5% — very low! any jerk is suspicious
DEFAULT_REGIME_SHIFT_THRESHOLD: float = 1.0  # composite score threshold
DEFAULT_MAX_REVIEW_INTERVAL: int = 24  # candles before forced review

# Minimum absolute value to treat a derivative as non-zero
_ZERO_FLOOR = 1e-9


# =============================================================================
# Core derivative dataclass
# =============================================================================


@dataclass
class MotionDerivatives:
    """
    Velocity, acceleration, and jerk for a single scalar indicator series.

    Computed from 4 consecutive candle values (most-recent first):
      [C0, C1, C2, C3]  where C0 = now, C1 = one step back, etc.
    """

    velocity: float  # C0 - C1
    acceleration: float  # C0 - 2·C1 + C2
    jerk: float  # C0 - 3·C1 + 3·C2 - C3

    @classmethod
    def from_candles(cls, candles: list[float]) -> MotionDerivatives:
        """
        Compute derivatives from 4 consecutive values (most-recent first).

        Args:
            candles: [C0, C1, C2, C3] — must contain at least 4 values.

        Raises:
            ValueError: if fewer than 4 values are provided.
        """
        if len(candles) < 4:
            raise ValueError(f"Need ≥4 candle values for jerk computation, got {len(candles)}")
        c0, c1, c2, c3 = candles[0], candles[1], candles[2], candles[3]
        return cls(
            velocity=c0 - c1,
            acceleration=c0 - 2 * c1 + c2,
            jerk=c0 - 3 * c1 + 3 * c2 - c3,
        )

    @property
    def accel_jerk_divergent(self) -> bool:
        """
        True when acceleration and jerk point in opposite directions.

        This is the leading reversal indicator: a strengthening move that is
        simultaneously losing second-order momentum is likely to reverse.
        Both must exceed the zero floor to avoid false positives on flat markets.
        """
        if abs(self.acceleration) < _ZERO_FLOOR or abs(self.jerk) < _ZERO_FLOOR:
            return False
        return (self.acceleration > 0) != (self.jerk > 0)

    @property
    def accel_jerk_divergence_strength(self) -> float:
        """Scalar magnitude of the accel-jerk divergence; 0.0 when not divergent."""
        if not self.accel_jerk_divergent:
            return 0.0
        return abs(self.acceleration) * abs(self.jerk)

    def exceeds_jerk_threshold(self, threshold: float = DEFAULT_JERK_THRESHOLD) -> bool:
        return abs(self.jerk) > threshold

    def exceeds_velocity_threshold(self, threshold: float = DEFAULT_VELOCITY_THRESHOLD) -> bool:
        return abs(self.velocity) > threshold

    def exceeds_acceleration_threshold(self, threshold: float = DEFAULT_ACCELERATION_THRESHOLD) -> bool:
        return abs(self.acceleration) > threshold


# =============================================================================
# Multi-indicator snapshot
# =============================================================================


@dataclass
class MarketMotionSnapshot:
    """
    Aggregated motion derivatives across multiple indicators.

    Keys in `indicators` are indicator names (e.g. "price", "volume",
    "rsi", "macd", "obv", "funding").  Values are their MotionDerivatives
    computed from the same candle window.
    """

    indicators: dict[str, MotionDerivatives]
    candle_idx: int = 0  # monotonically increasing, used by time-fallback trigger

    def get_accel_jerk_divergences(self) -> list[str]:
        """Return names of indicators whose accel and jerk diverge in sign."""
        return [name for name, m in self.indicators.items() if m.accel_jerk_divergent]

    def get_cross_indicator_divergences(self) -> list[tuple[str, str]]:
        """
        Return pairs of indicators whose VELOCITY vectors disagree in direction.

        A positive velocity in one indicator and a negative velocity in another
        (both exceeding the zero floor) indicates they are pulling in opposite
        directions — a classic divergence signal.
        """
        names = list(self.indicators.keys())
        pairs: list[tuple[str, str]] = []
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a = self.indicators[names[i]]
                b = self.indicators[names[j]]
                # Both must have meaningful velocity
                if abs(a.velocity) < _ZERO_FLOOR or abs(b.velocity) < _ZERO_FLOOR:
                    continue
                if (a.velocity > 0) != (b.velocity > 0):
                    pairs.append((names[i], names[j]))
        return pairs

    def regime_shift_score(self) -> float:
        """
        Composite score measuring how much the market is shifting.

        Score = Σ(accel_jerk_divergence_strength) + len(cross_divergences) × 0.5

        Higher score → more evidence of regime shift.
        Scores above DEFAULT_REGIME_SHIFT_THRESHOLD trigger a roster review.
        """
        score = sum(m.accel_jerk_divergence_strength for m in self.indicators.values())
        score += len(self.get_cross_indicator_divergences()) * 0.5
        return score


# =============================================================================
# Trigger result and recommendation
# =============================================================================


class SwapRecommendation(StrEnum):
    NONE = "none"  # No trigger fired
    KEEP = "keep"  # Trigger fired but roster is still a good fit
    SWAP = "swap"  # One or two positions should change
    FULL_ROTATION = "full_rotation"  # Regime shifted enough to replace entire roster


@dataclass
class TriggerResult:
    """Output of evaluate_swap_triggers()."""

    triggered: bool
    reasons: list[str] = field(default_factory=list)
    regime_shift_score: float = 0.0
    recommendation: SwapRecommendation = SwapRecommendation.NONE

    # Which of the 5 trigger conditions fired
    jerk_exceeded: bool = False
    accel_jerk_diverged: bool = False
    cross_indicator_diverged: bool = False
    score_threshold_exceeded: bool = False
    time_fallback_fired: bool = False


# =============================================================================
# Trigger evaluation
# =============================================================================


def evaluate_swap_triggers(
    snapshot: MarketMotionSnapshot,
    candles_since_last_swap: int,
    jerk_threshold: float = DEFAULT_JERK_THRESHOLD,
    acceleration_threshold: float = DEFAULT_ACCELERATION_THRESHOLD,
    regime_shift_threshold: float = DEFAULT_REGIME_SHIFT_THRESHOLD,
    max_review_interval: int = DEFAULT_MAX_REVIEW_INTERVAL,
    cross_divergence_min: int = 2,
) -> TriggerResult:
    """
    Evaluate all 5 roster swap trigger conditions against the current snapshot.

    Args:
        snapshot: Current multi-indicator motion snapshot.
        candles_since_last_swap: Candles elapsed since the last roster decision.
        jerk_threshold: |jerk| threshold per indicator.
        acceleration_threshold: |acceleration| threshold (not a trigger alone, used
            for composite score weighting).
        regime_shift_threshold: Composite score threshold.
        max_review_interval: Force a review after this many candles regardless.
        cross_divergence_min: Minimum number of disagreeing indicator pairs to
            trigger the cross-divergence condition.

    Returns:
        TriggerResult with triggered flag, reasons, score, and recommendation.
    """
    result = TriggerResult(triggered=False)
    reasons: list[str] = []

    # --- Trigger 1: Jerk threshold ----------------------------------------
    jerk_exceeded_indicators = [
        name for name, m in snapshot.indicators.items() if m.exceeds_jerk_threshold(jerk_threshold)
    ]
    if jerk_exceeded_indicators:
        result.jerk_exceeded = True
        reasons.append(f"jerk_exceeded:{','.join(jerk_exceeded_indicators)}")

    # --- Trigger 2: Accel-jerk divergence ----------------------------------
    diverged = snapshot.get_accel_jerk_divergences()
    if diverged:
        result.accel_jerk_diverged = True
        reasons.append(f"accel_jerk_diverged:{','.join(diverged)}")

    # --- Trigger 3: Cross-indicator divergence (≥ cross_divergence_min) ---
    cross_pairs = snapshot.get_cross_indicator_divergences()
    if len(cross_pairs) >= cross_divergence_min:
        result.cross_indicator_diverged = True
        pair_labels = [f"{a}↔{b}" for a, b in cross_pairs[:3]]  # cap label length
        reasons.append(f"cross_divergence:{','.join(pair_labels)}")

    # --- Trigger 4: Composite regime shift score ---------------------------
    score = snapshot.regime_shift_score()
    result.regime_shift_score = score
    if score >= regime_shift_threshold:
        result.score_threshold_exceeded = True
        reasons.append(f"regime_shift_score:{score:.3f}>={regime_shift_threshold}")

    # --- Trigger 5: Time fallback ------------------------------------------
    if candles_since_last_swap >= max_review_interval:
        result.time_fallback_fired = True
        reasons.append(f"time_fallback:{candles_since_last_swap}>={max_review_interval}")

    # --- Aggregate -----------------------------------------------------------
    result.triggered = bool(reasons)
    result.reasons = reasons

    if result.triggered:
        result.recommendation = _derive_recommendation(score, regime_shift_threshold, reasons)

    return result


def _derive_recommendation(
    score: float,
    threshold: float,
    reasons: list[str],
) -> SwapRecommendation:
    """
    Map the composite score + active triggers to a swap recommendation.

    Full rotation if score is 2× threshold or 3+ triggers fired (clear regime
    shift); single swap otherwise; KEEP if only the time fallback fired with
    a low score (routine check, no evidence of shift).
    """
    trigger_count = len(reasons)

    if trigger_count == 1 and "time_fallback" in reasons[0] and score < threshold:
        return SwapRecommendation.KEEP

    if score >= threshold * 2 or trigger_count >= 3:
        return SwapRecommendation.FULL_ROTATION

    return SwapRecommendation.SWAP
