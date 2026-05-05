"""
Local extrema detection for price and indicator series.

find_local_extrema(values, window=5, min_prominence=0.0)
    Returns a list of Extremum for every local min/max, each enriched with:

    run_before  -- consecutive same-direction closes immediately into the pivot
    run_after   -- consecutive reversal closes immediately out of the pivot
    pct_above   -- {lookback: fraction of last-N closes strictly above this value}
    pct_below   -- {lookback: fraction of last-N closes strictly below this value}

    Lookback windows for pct_above/pct_below: PERCENTILE_WINDOWS = (5,10,15,20,25,50,100)

Typical trading uses:
    - Support/resistance detection (window=10, min_prominence=0.5%)
    - Indicator turning points (window=3, min_prominence=0)
    - Run exhaustion: long run_before + short run_after => weak reversal
    - Price-level significance: low pct_above at a MAX => historically rare high
"""

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

PERCENTILE_WINDOWS = (5, 10, 15, 20, 25, 50, 100)

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


@dataclass
class Extremum:
    index: int
    value: float
    kind: str  # 'min' or 'max'

    # Consecutive same-direction close-to-close candles leading into this pivot.
    # For a MAX: number of up-closes (close[j] > close[j-1]) immediately before index.
    # For a MIN: number of down-closes immediately before index.
    run_before: int = 0

    # Consecutive reversal candles immediately after this pivot.
    # For a MAX: number of down-closes starting at index+1.
    # For a MIN: number of up-closes starting at index+1.
    # None when the extremum is too close to the end of the series.
    run_after: int | None = None

    # Fraction of the last-N closes strictly above this extremum's value,
    # keyed by lookback window from PERCENTILE_WINDOWS.
    # Low value at a MAX => historically rare high (strong resistance).
    pct_above: dict[int, float] = field(default_factory=dict)

    # Fraction of the last-N closes strictly below this extremum's value,
    # keyed by lookback window from PERCENTILE_WINDOWS.
    # Low value at a MIN => historically rare low (strong support).
    pct_below: dict[int, float] = field(default_factory=dict)


def find_local_extrema(
    values: list[float],
    window: int = 5,
    min_prominence: float = 0.0,
) -> list[Extremum]:
    """
    Detect local minima and maxima in a numeric series.

    Args:
        values: Ordered series (oldest first, newest last).
        window: Number of bars on each side that must be strictly lower (for max)
                or higher (for min) than the candidate point.
        min_prominence: Minimum absolute distance between the extremum and the
                        closest neighbour within the window. Use 0 to disable.

    Returns:
        List of Extremum sorted by index, each with run_before, run_after,
        pct_above, pct_below populated.
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if not values:
        return []
    if len(values) < 2 * window + 1:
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
# Secondary metric helpers
# ---------------------------------------------------------------------------


def _run_before(values: list[float], i: int, kind: str) -> int:
    """Count consecutive same-direction closes immediately before index i."""
    count = 0
    j = i - 1
    while j >= 1:
        curr, prev = values[j], values[j - 1]
        if curr is None or prev is None:
            break
        if kind == "max":
            if curr > prev:
                count += 1
            else:
                break
        else:
            if curr < prev:
                count += 1
            else:
                break
        j -= 1
    return count


def _run_after(values: list[float], i: int, kind: str) -> int | None:
    """Count consecutive reversal closes immediately after index i."""
    n = len(values)
    if i + 1 >= n:
        return None
    count = 0
    j = i + 1
    while j < n:
        curr, prev = values[j], values[j - 1]
        if curr is None or prev is None:
            break
        if kind == "max":
            if curr < prev:
                count += 1
            else:
                break
        else:
            if curr > prev:
                count += 1
            else:
                break
        j += 1
    return count


def _pct_bands(
    values: list[float], i: int, v: float
) -> tuple[dict[int, float], dict[int, float]]:
    """
    For each window in PERCENTILE_WINDOWS, compute the fraction of the last-N
    closes (before index i) that are strictly above / strictly below v.
    """
    pct_above: dict[int, float] = {}
    pct_below: dict[int, float] = {}
    for w in PERCENTILE_WINDOWS:
        start = max(0, i - w)
        window_vals = [x for x in values[start:i] if x is not None]
        n_w = len(window_vals)
        if n_w == 0:
            pct_above[w] = 0.0
            pct_below[w] = 0.0
        else:
            pct_above[w] = sum(1 for x in window_vals if x > v) / n_w
            pct_below[w] = sum(1 for x in window_vals if x < v) / n_w
    return pct_above, pct_below


def _pct_bands_numpy(
    arr: "np.ndarray", i: int, v: float
) -> tuple[dict[int, float], dict[int, float]]:
    pct_above: dict[int, float] = {}
    pct_below: dict[int, float] = {}
    for w in PERCENTILE_WINDOWS:
        start = max(0, i - w)
        segment = arr[start:i]
        segment = segment[np.isfinite(segment)]
        n_w = len(segment)
        if n_w == 0:
            pct_above[w] = 0.0
            pct_below[w] = 0.0
        else:
            pct_above[w] = float(np.sum(segment > v)) / n_w
            pct_below[w] = float(np.sum(segment < v)) / n_w
    return pct_above, pct_below


# ---------------------------------------------------------------------------
# Core implementations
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
        neighbours = [x for x in left + right if x is not None]

        if not neighbours:
            continue

        kind: str | None = None
        if all(v > x for x in neighbours):
            if min_prominence <= 0.0 or (v - max(neighbours)) >= min_prominence:
                kind = "max"
        elif all(v < x for x in neighbours):
            if min_prominence <= 0.0 or (min(neighbours) - v) >= min_prominence:
                kind = "min"

        if kind is None:
            continue

        pct_above, pct_below = _pct_bands(values, i, v)
        results.append(
            Extremum(
                index=i,
                value=v,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_above=pct_above,
                pct_below=pct_below,
            )
        )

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

        kind: str | None = None
        if v > neighbourhood.max():
            if min_prominence <= 0.0 or (v - neighbourhood.max()) >= min_prominence:
                kind = "max"
        elif v < neighbourhood.min():
            if min_prominence <= 0.0 or (neighbourhood.min() - v) >= min_prominence:
                kind = "min"

        if kind is None:
            continue

        fv = float(v)
        pct_above, pct_below = _pct_bands_numpy(arr, i, fv)
        results.append(
            Extremum(
                index=i,
                value=fv,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_above=pct_above,
                pct_below=pct_below,
            )
        )

    return results
