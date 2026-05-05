"""
Local extrema detection with ranking metrics, single- and multi-timeframe.

Single-TF:
    find_local_extrema(values, window=5, min_prominence=0.0)
    Returns list[Extremum], each carrying:

    run_before   -- consecutive same-direction closes leading into the pivot
    run_after    -- consecutive reversal closes immediately out of the pivot
    pct_above    -- {lookback: fraction of last-N closes above this value}
    pct_below    -- {lookback: fraction of last-N closes below this value}
    slope_before -- {window: normalized linear slope of N candles before}
    slope_after  -- {window: normalized linear slope of N candles after}

    Slopes are normalized by the extremum value (dimensionless %/candle).
    Steep opposing slopes indicate a sharp reversal; shallow = gradual turn.

    Lookback windows for pct_above/pct_below: PERCENTILE_WINDOWS
    Lookback windows for slope_before/slope_after:  SLOPE_WINDOWS

Multi-TF:
    find_multi_tf_extrema(series_by_tf, window, min_prominence)
    Runs find_local_extrema on each TF series and returns
    {tf_label: list[Extremum]}.

    To bundle results for a single temporal position use MultiTFExtremum.
    Index->timestamp alignment is the caller's responsibility (this utility
    is pure-Python with no DB access).
"""

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

PERCENTILE_WINDOWS = (5, 10, 15, 20, 25, 50, 100)
SLOPE_WINDOWS = (5, 10, 15, 20, 25, 50, 100, 200)

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Extremum:
    """A local minimum or maximum on a single timeframe series."""

    index: int
    value: float
    kind: str  # 'min' or 'max'

    # Consecutive same-direction close-to-close candles leading into this pivot.
    run_before: int = 0

    # Consecutive reversal candles immediately after this pivot.
    # None when too close to the end of the series to measure.
    run_after: int | None = None

    # Fraction of last-N closes strictly above / below this value.
    # Keyed by window size from PERCENTILE_WINDOWS.
    pct_above: dict[int, float] = field(default_factory=dict)
    pct_below: dict[int, float] = field(default_factory=dict)

    # Linear regression slope of the N candles before / after the pivot,
    # normalized by the extremum value (%/candle).
    # Positive slope_before + negative slope_after => classic MAX reversal.
    # Large magnitudes at small windows => sharp V-shape.
    # Keyed by window size from SLOPE_WINDOWS.
    slope_before: dict[int, float] = field(default_factory=dict)
    slope_after: dict[int, float] = field(default_factory=dict)


@dataclass
class MultiTFExtremum:
    """
    Ranking context for a single temporal position across multiple timeframes.

    Build by aligning find_multi_tf_extrema results via timestamps:

        results = find_multi_tf_extrema({"1h": h1_closes, "4h": h4_closes, "1d": d1_closes})
        # ... align by timestamp ...
        mtf = MultiTFExtremum(
            kind="min",
            by_tf={"1h": results["1h"][i], "4h": results["4h"][j], "1d": None},
        )

    confluence counts how many TFs detected an extremum at this position.
    Higher confluence => more significant pivot for ranking purposes.
    """

    kind: str  # 'min' or 'max' (as detected on the primary / base TF)

    # Per-TF Extremum, or None if this position is not an extremum on that TF.
    by_tf: dict[str, Extremum | None] = field(default_factory=dict)

    # Number of TFs where this position is detected as an extremum.
    confluence: int = 0

    def __post_init__(self) -> None:
        if self.confluence == 0:
            self.confluence = sum(1 for e in self.by_tf.values() if e is not None)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def find_local_extrema(
    values: list[float],
    window: int = 5,
    min_prominence: float = 0.0,
) -> list[Extremum]:
    """
    Detect local minima and maxima in a single timeframe series.

    Args:
        values: Ordered closes (oldest first, newest last).
        window: Bars on each side that must be strictly lower (max) or
                higher (min) than the candidate point.
        min_prominence: Minimum absolute gap between the extremum and its
                        closest neighbour in the window. 0 disables the filter.

    Returns:
        List of Extremum sorted by index, each with ranking metrics.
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


def find_multi_tf_extrema(
    series_by_tf: dict[str, list[float]],
    window: int = 5,
    min_prominence: float = 0.0,
    window_by_tf: dict[str, int] | None = None,
) -> dict[str, list[Extremum]]:
    """
    Run find_local_extrema independently on each timeframe series.

    Args:
        series_by_tf: Mapping of TF label to close series, e.g.
                      {"1m": [...], "5m": [...], "15m": [...], "30m": [...],
                       "1h": [...], "4h": [...], "1d": [...]}.
                      Each series may have a different length.
        window: Default window for every TF that is not in window_by_tf.
        min_prominence: Passed through to find_local_extrema for every TF.
        window_by_tf: Per-TF window overrides. A window=5 on 1m is 5 minutes
                      of context; the same window=5 on 1d is 5 days — very
                      different sensitivity. Supply explicit windows for each TF
                      to control this independently, e.g.
                      {"1m": 10, "5m": 8, "15m": 6, "30m": 5,
                       "1h": 5, "4h": 4, "1d": 3}.

    Returns:
        {tf_label: [Extremum, ...]} — one list per timeframe, each Extremum
        carrying the full ranking metrics (run_before, run_after, pct_above,
        pct_below, slope_before, slope_after) relative to its own series.

    Index->timestamp alignment across TFs is the caller's responsibility.
    Use MultiTFExtremum to bundle aligned results for a single temporal position.
    """
    overrides = window_by_tf or {}
    return {
        label: find_local_extrema(values, overrides.get(label, window), min_prominence)
        for label, values in series_by_tf.items()
    }


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def _run_before(values: list[float], i: int, kind: str) -> int:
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
    pct_above: dict[int, float] = {}
    pct_below: dict[int, float] = {}
    for w in PERCENTILE_WINDOWS:
        segment = [x for x in values[max(0, i - w) : i] if x is not None]
        n_w = len(segment)
        if n_w == 0:
            pct_above[w] = 0.0
            pct_below[w] = 0.0
        else:
            pct_above[w] = sum(1 for x in segment if x > v) / n_w
            pct_below[w] = sum(1 for x in segment if x < v) / n_w
    return pct_above, pct_below


def _linslope_pure(segment: list[float]) -> float:
    n = len(segment)
    if n < 2:
        return 0.0
    mean_y = sum(segment) / n
    if mean_y == 0.0:
        return 0.0
    mean_x = (n - 1) / 2.0
    num = sum((idx - mean_x) * (y - mean_y) for idx, y in enumerate(segment))
    den = sum((idx - mean_x) ** 2 for idx in range(n))
    raw = num / den if den > 0.0 else 0.0
    return raw / mean_y


def _slopes(
    values: list[float], i: int
) -> tuple[dict[int, float], dict[int, float]]:
    n = len(values)
    slope_before: dict[int, float] = {}
    slope_after: dict[int, float] = {}
    for w in SLOPE_WINDOWS:
        before = [x for x in values[max(0, i - w) : i] if x is not None]
        slope_before[w] = _linslope_pure(before) if before else 0.0
        after = [x for x in values[i + 1 : min(n, i + 1 + w)] if x is not None]
        slope_after[w] = _linslope_pure(after) if after else 0.0
    return slope_before, slope_after


def _pct_bands_numpy(
    arr: "np.ndarray", i: int, v: float
) -> tuple[dict[int, float], dict[int, float]]:
    pct_above: dict[int, float] = {}
    pct_below: dict[int, float] = {}
    for w in PERCENTILE_WINDOWS:
        seg = arr[max(0, i - w) : i]
        seg = seg[np.isfinite(seg)]
        n_w = len(seg)
        if n_w == 0:
            pct_above[w] = 0.0
            pct_below[w] = 0.0
        else:
            pct_above[w] = float(np.sum(seg > v)) / n_w
            pct_below[w] = float(np.sum(seg < v)) / n_w
    return pct_above, pct_below


def _linslope_numpy(seg: "np.ndarray") -> float:
    seg = seg[np.isfinite(seg)]
    n = len(seg)
    if n < 2:
        return 0.0
    mean_y = seg.mean()
    if mean_y == 0.0:
        return 0.0
    x = np.arange(n, dtype=float)
    raw = float(np.polyfit(x, seg, 1)[0])
    return raw / float(mean_y)


def _slopes_numpy(
    arr: "np.ndarray", i: int
) -> tuple[dict[int, float], dict[int, float]]:
    n = len(arr)
    slope_before: dict[int, float] = {}
    slope_after: dict[int, float] = {}
    for w in SLOPE_WINDOWS:
        slope_before[w] = _linslope_numpy(arr[max(0, i - w) : i])
        slope_after[w] = _linslope_numpy(arr[i + 1 : min(n, i + 1 + w)])
    return slope_before, slope_after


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
        slope_before, slope_after = _slopes(values, i)
        results.append(
            Extremum(
                index=i,
                value=v,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_above=pct_above,
                pct_below=pct_below,
                slope_before=slope_before,
                slope_after=slope_after,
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
        slope_before, slope_after = _slopes_numpy(arr, i)
        results.append(
            Extremum(
                index=i,
                value=fv,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_above=pct_above,
                pct_below=pct_below,
                slope_before=slope_before,
                slope_after=slope_after,
            )
        )

    return results
