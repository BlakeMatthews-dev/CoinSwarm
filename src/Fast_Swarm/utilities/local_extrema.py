"""
Local extrema detection for price and indicator series.

find_local_extrema(values, window=5, min_prominence=0.0)
    Returns a list of Extremum(index, value, kind) for every local min/max.

A point at index i is a local maximum if it is strictly greater than all
neighbours within [i-window, i+window] (boundary points are skipped).
min_prominence filters out shallow peaks/troughs: the extremum must differ
from the worst neighbour in the window by at least that amount.

Typical trading uses:
    - Support/resistance detection (window=10, min_prominence=0.5%)
    - Indicator turning points (window=3, min_prominence=0)
    - Multi-window sweep: call with window=3,5,10 and merge results
"""

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


@dataclass(frozen=True)
class Extremum:
    index: int
    value: float
    kind: str  # 'min' or 'max'


def find_local_extrema(
    values: list[float],
    window: int = 5,
    min_prominence: float = 0.0,
) -> list[Extremum]:
    """
    Detect local minima and maxima in a numeric series.

    Args:
        values: Ordered series (oldest first, newest last).
        window: Number of bars on each side that must be lower (for max) or
                higher (for min) than the candidate point.
        min_prominence: Minimum absolute distance between the extremum and the
                        closest neighbour within the window. Use 0 to disable.

    Returns:
        List of Extremum sorted by index.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if not values:
        return []

    n = len(values)
    if n < 2 * window + 1:
        return []

    if _HAS_NUMPY:
        return _find_extrema_numpy(values, window, min_prominence)
    return _find_extrema_pure(values, window, min_prominence)


def find_local_minima(
    values: list[float],
    window: int = 5,
    min_prominence: float = 0.0,
) -> list[Extremum]:
    """Return only local minima from find_local_extrema."""
    return [e for e in find_local_extrema(values, window, min_prominence) if e.kind == "min"]


def find_local_maxima(
    values: list[float],
    window: int = 5,
    min_prominence: float = 0.0,
) -> list[Extremum]:
    """Return only local maxima from find_local_extrema."""
    return [e for e in find_local_extrema(values, window, min_prominence) if e.kind == "max"]


# ---------------------------------------------------------------------------
# Internal implementations
# ---------------------------------------------------------------------------


def _find_extrema_pure(
    values: list[float],
    window: int,
    min_prominence: float,
) -> list[Extremum]:
    n = len(values)
    results: list[Extremum] = []

    for i in range(window, n - window):
        v = values[i]
        if v is None:
            continue

        left = values[i - window : i]
        right = values[i + 1 : i + window + 1]
        neighbours = left + right
        neighbours = [x for x in neighbours if x is not None]

        if not neighbours:
            continue

        if all(v > x for x in neighbours):
            if min_prominence <= 0.0 or (v - max(neighbours)) >= min_prominence:
                results.append(Extremum(index=i, value=v, kind="max"))

        elif all(v < x for x in neighbours):
            if min_prominence <= 0.0 or (min(neighbours) - v) >= min_prominence:
                results.append(Extremum(index=i, value=v, kind="min"))

    return results


def _find_extrema_numpy(
    values: list[float],
    window: int,
    min_prominence: float,
) -> list[Extremum]:
    arr = np.array(values, dtype=float)
    n = len(arr)
    results: list[Extremum] = []

    for i in range(window, n - window):
        v = arr[i]
        if not np.isfinite(v):
            continue

        neighbourhood = np.concatenate([arr[i - window : i], arr[i + 1 : i + window + 1]])
        neighbourhood = neighbourhood[np.isfinite(neighbourhood)]

        if len(neighbourhood) == 0:
            continue

        if v > neighbourhood.max():
            if min_prominence <= 0.0 or (v - neighbourhood.max()) >= min_prominence:
                results.append(Extremum(index=i, value=float(v), kind="max"))

        elif v < neighbourhood.min():
            if min_prominence <= 0.0 or (neighbourhood.min() - v) >= min_prominence:
                results.append(Extremum(index=i, value=float(v), kind="min"))

    return results
