"""Roster Sizing Service.

Finds the natural elite-vs-tail dividing line in a ranked descending list
of scores (typically expected-alpha values), using the Kneedle algorithm
with a largest-gap fallback. Returns a floating roster size that adapts
to the shape of the data: a small roster when the top tier is clearly
separated, a larger roster when the curve is flatter.

The service is generic: it knows nothing about agents, regimes, or alpha.
It takes any sorted descending numeric series and returns an integer count.
"""

from __future__ import annotations

from dataclasses import dataclass

from kneed import KneeLocator  # type: ignore[import-untyped]


@dataclass(frozen=True)
class KneePoint:
    """Result of a break-point detection on a ranked descending series."""

    size: int
    """Recommended roster size: 1-indexed count of elite picks."""

    method: str
    """Which path produced the size: 'kneedle' | 'largest_gap' | 'min_size' | 'max_cap'."""

    knee_value: float | None
    """Value at the knee (sorted_values[size - 1]) if a knee was found, else None."""

    confidence: float | None
    """Kneedle's normalized knee y-value, or None for fallback paths."""


def find_roster_size(
    sorted_values: list[float],
    sensitivity: float = 0.75,
    max_size: int = 25,
    min_size: int = 1,
) -> KneePoint:
    """Find the natural roster size from a ranked descending value series.

    Args:
        sorted_values: Scores sorted descending. sorted_values[0] is the best.
        sensitivity: Kneedle's S parameter. Lower = more sensitive (larger rosters).
            Default 0.75 is slightly more inclusive than Kneedle's canonical S=1.0.
        max_size: Hard upper cap on roster size.
        min_size: Hard lower floor on roster size.

    Returns:
        KneePoint with the recommended size and metadata about which method fired.
    """
    n = len(sorted_values)

    if n <= min_size:
        return KneePoint(size=n, method="min_size", knee_value=None, confidence=None)

    # Primary: Kneedle. Returns None on degenerate / flat curves; can raise on bad inputs.
    try:
        kl = KneeLocator(
            x=list(range(n)),
            y=sorted_values,
            curve="convex",
            direction="decreasing",
            S=sensitivity,
        )
        knee_idx = kl.knee
        if knee_idx is not None:
            raw_size = int(knee_idx) + 1
            clamped = max(min_size, min(raw_size, max_size))
            method = "max_cap" if clamped < raw_size else "kneedle"
            confidence = float(kl.norm_knee_y) if kl.norm_knee_y is not None else None
            return KneePoint(
                size=clamped,
                method=method,
                knee_value=sorted_values[clamped - 1],
                confidence=confidence,
            )
    except (ValueError, IndexError):
        pass  # fall through to fallback

    # Fallback: largest single-step drop within the top max_size positions.
    search_end = min(max_size, n - 1)
    largest_gap = 0.0
    gap_idx = min_size
    for i in range(min_size - 1, search_end):
        gap = sorted_values[i] - sorted_values[i + 1]
        if gap > largest_gap:
            largest_gap = gap
            gap_idx = i + 1

    if largest_gap <= 0.0:
        # Flat / non-decreasing tail: nothing to separate on. Return floor.
        return KneePoint(size=min_size, method="min_size", knee_value=None, confidence=None)

    clamped = max(min_size, min(gap_idx, max_size))
    return KneePoint(
        size=clamped,
        method="largest_gap",
        knee_value=sorted_values[clamped - 1],
        confidence=None,
    )
