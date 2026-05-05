"""
Local extrema detection with ranking metrics, single- and multi-timeframe.

Single-TF:
    find_local_extrema(values, window=5, min_prominence=0.0)
    Returns list[Extremum], each carrying:

    run_before    -- consecutive same-direction closes leading into the pivot
    run_after     -- consecutive reversal closes immediately out of the pivot
    pct_before    -- PctContext(above, below) for same-TF candles before pivot
    pct_after     -- PctContext(above, below) for same-TF candles after pivot
    slope_before  -- {window: normalized linear slope of N candles before}
    slope_after   -- {window: normalized linear slope of N candles after}

    pct_before.above[N] = fraction of last-N same-TF closes strictly above value
    pct_before.below[N] = fraction of last-N same-TF closes strictly below value
    (same structure for pct_after, looking forward)

    Slopes normalized by extremum value (%/candle). Steep opposing slopes = sharp reversal.

    Lookback windows for pct_before/pct_after: PERCENTILE_WINDOWS
    Lookback windows for slope_before/slope_after: SLOPE_WINDOWS

Multi-TF:
    find_multi_tf_extrema(series_by_tf, tf_minutes, window, window_by_tf, min_prominence)

    When tf_minutes is supplied each Extremum is also enriched with:

    sub_tf_before -- {sub_tf_label: PctContext} using sub-TF candles that fall
                     inside the N parent-TF bars before this pivot
    sub_tf_after  -- {sub_tf_label: PctContext} same, for N bars after

    Example: a 4h extremum at index i, tf_minutes={"4h":240,"30m":30} ->
      sub_tf_before["30m"].above[5] = fraction of the 40 thirty-minute closes
      (5 four-hour bars x 8 thirty-minute bars each) before this 4h pivot
      that are strictly above the pivot value.

    Index->timestamp alignment is the caller's responsibility.
    Use MultiTFExtremum to bundle aligned results for one temporal position.
"""

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

PERCENTILE_WINDOWS = (2, 4, 8, 16, 32, 64, 128, 256)
SLOPE_WINDOWS = (2, 4, 8, 16, 32, 64, 128, 256)

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class PctContext:
    """Percentile bands for a contiguous segment of candles relative to a value."""

    # Fraction of candles in the segment strictly above the extremum value.
    above: dict[int, float] = field(default_factory=dict)
    # Fraction of candles in the segment strictly below the extremum value.
    below: dict[int, float] = field(default_factory=dict)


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

    # Same-TF percentile context keyed by window size (PERCENTILE_WINDOWS).
    pct_before: PctContext = field(default_factory=PctContext)
    pct_after: PctContext = field(default_factory=PctContext)

    # Cross-TF percentile context (populated by find_multi_tf_extrema).
    # For each smaller TF: % of its candles inside the N parent-TF bars
    # before / after this pivot that are above / below the pivot value.
    # Keyed by sub-TF label, then window size (in parent-TF bars).
    sub_tf_before: dict[str, PctContext] = field(default_factory=dict)
    sub_tf_after: dict[str, PctContext] = field(default_factory=dict)

    # Linear regression slope of the N candles before / after the pivot,
    # normalized by the extremum value (%/candle).
    # Keyed by window size from SLOPE_WINDOWS.
    slope_before: dict[int, float] = field(default_factory=dict)
    slope_after: dict[int, float] = field(default_factory=dict)


@dataclass
class MultiTFExtremum:
    """
    Ranking context for a single temporal position across multiple timeframes.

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
        List of Extremum sorted by index. pct_before/pct_after use same-TF
        candles. sub_tf_before/sub_tf_after are empty (no sub-series available).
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
    tf_minutes: dict[str, int] | None = None,
) -> dict[str, list[Extremum]]:
    """
    Run find_local_extrema independently on each timeframe series, then
    enrich each extremum with cross-TF percentile context when tf_minutes
    is supplied.

    Args:
        series_by_tf: {"1m": [...], "5m": [...], "15m": [...], "30m": [...],
                       "1h": [...], "4h": [...], "1d": [...]}.
        window: Default detection window for every TF.
        min_prominence: Passed to find_local_extrema for every TF.
        window_by_tf: Per-TF window overrides, e.g.
                      {"1m": 10, "5m": 8, "15m": 6, "30m": 5,
                       "1h": 5, "4h": 4, "1d": 3}.
        tf_minutes: Size of each TF in minutes, e.g.
                    {"1m": 1, "5m": 5, "15m": 15, "30m": 30,
                     "1h": 60, "4h": 240, "1d": 1440}.
                    Required to compute sub_tf_before / sub_tf_after.
                    TFs not present are treated as having no sub-TF data.

    Returns:
        {tf_label: [Extremum, ...]} — each Extremum has sub_tf_before /
        sub_tf_after populated for every smaller TF in series_by_tf.
    """
    overrides = window_by_tf or {}
    results: dict[str, list[Extremum]] = {
        label: find_local_extrema(values, overrides.get(label, window), min_prominence)
        for label, values in series_by_tf.items()
    }

    if tf_minutes:
        _enrich_sub_tf_pct(results, series_by_tf, tf_minutes)

    return results


# ---------------------------------------------------------------------------
# Cross-TF enrichment
# ---------------------------------------------------------------------------


def _enrich_sub_tf_pct(
    results: dict[str, list[Extremum]],
    series_by_tf: dict[str, list[float]],
    tf_minutes: dict[str, int],
) -> None:
    """Mutate each Extremum to add sub_tf_before / sub_tf_after."""
    for parent_label, extrema in results.items():
        parent_mins = tf_minutes.get(parent_label)
        if parent_mins is None:
            continue

        for sub_label, sub_series in series_by_tf.items():
            sub_mins = tf_minutes.get(sub_label)
            if sub_mins is None or sub_mins >= parent_mins:
                continue  # only process genuinely smaller TFs

            # Integer ratio: how many sub bars per one parent bar
            ratio = parent_mins // sub_mins
            if ratio < 1:
                continue

            n_sub = len(sub_series)
            for ex in extrema:
                i = ex.index
                v = ex.value
                before_above: dict[int, float] = {}
                before_below: dict[int, float] = {}
                after_above: dict[int, float] = {}
                after_below: dict[int, float] = {}

                for w in PERCENTILE_WINDOWS:
                    # Before: N parent bars -> N * ratio sub bars
                    sub_end_b = i * ratio
                    sub_start_b = max(0, (i - w) * ratio)
                    seg_b = [
                        x for x in sub_series[sub_start_b:sub_end_b]
                        if x is not None
                    ]
                    n_b = len(seg_b)
                    before_above[w] = sum(1 for x in seg_b if x > v) / n_b if n_b else 0.0
                    before_below[w] = sum(1 for x in seg_b if x < v) / n_b if n_b else 0.0

                    # After: N parent bars -> N * ratio sub bars
                    sub_start_a = (i + 1) * ratio
                    sub_end_a = min(n_sub, (i + 1 + w) * ratio)
                    seg_a = [
                        x for x in sub_series[sub_start_a:sub_end_a]
                        if x is not None
                    ]
                    n_a = len(seg_a)
                    after_above[w] = sum(1 for x in seg_a if x > v) / n_a if n_a else 0.0
                    after_below[w] = sum(1 for x in seg_a if x < v) / n_a if n_a else 0.0

                ex.sub_tf_before[sub_label] = PctContext(above=before_above, below=before_below)
                ex.sub_tf_after[sub_label] = PctContext(above=after_above, below=after_below)


# ---------------------------------------------------------------------------
# Single-TF metric helpers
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


def _pct_context_both(
    values: list[float], i: int, v: float
) -> tuple[PctContext, PctContext]:
    """Build pct_before and pct_after using the same-TF series."""
    n = len(values)
    b_above: dict[int, float] = {}
    b_below: dict[int, float] = {}
    a_above: dict[int, float] = {}
    a_below: dict[int, float] = {}

    for w in PERCENTILE_WINDOWS:
        seg_b = [x for x in values[max(0, i - w) : i] if x is not None]
        n_b = len(seg_b)
        b_above[w] = sum(1 for x in seg_b if x > v) / n_b if n_b else 0.0
        b_below[w] = sum(1 for x in seg_b if x < v) / n_b if n_b else 0.0

        seg_a = [x for x in values[i + 1 : min(n, i + 1 + w)] if x is not None]
        n_a = len(seg_a)
        a_above[w] = sum(1 for x in seg_a if x > v) / n_a if n_a else 0.0
        a_below[w] = sum(1 for x in seg_a if x < v) / n_a if n_a else 0.0

    return PctContext(above=b_above, below=b_below), PctContext(above=a_above, below=a_below)


def _pct_context_both_numpy(
    arr: "np.ndarray", i: int, v: float
) -> tuple[PctContext, PctContext]:
    n = len(arr)
    b_above: dict[int, float] = {}
    b_below: dict[int, float] = {}
    a_above: dict[int, float] = {}
    a_below: dict[int, float] = {}

    for w in PERCENTILE_WINDOWS:
        seg_b = arr[max(0, i - w) : i]
        seg_b = seg_b[np.isfinite(seg_b)]
        n_b = len(seg_b)
        b_above[w] = float(np.sum(seg_b > v)) / n_b if n_b else 0.0
        b_below[w] = float(np.sum(seg_b < v)) / n_b if n_b else 0.0

        seg_a = arr[i + 1 : min(n, i + 1 + w)]
        seg_a = seg_a[np.isfinite(seg_a)]
        n_a = len(seg_a)
        a_above[w] = float(np.sum(seg_a > v)) / n_a if n_a else 0.0
        a_below[w] = float(np.sum(seg_a < v)) / n_a if n_a else 0.0

    return PctContext(above=b_above, below=b_below), PctContext(above=a_above, below=a_below)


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


def _slopes(values: list[float], i: int) -> tuple[dict[int, float], dict[int, float]]:
    n = len(values)
    slope_before: dict[int, float] = {}
    slope_after: dict[int, float] = {}
    for w in SLOPE_WINDOWS:
        before = [x for x in values[max(0, i - w) : i] if x is not None]
        slope_before[w] = _linslope_pure(before) if before else 0.0
        after = [x for x in values[i + 1 : min(n, i + 1 + w)] if x is not None]
        slope_after[w] = _linslope_pure(after) if after else 0.0
    return slope_before, slope_after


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


def _slopes_numpy(arr: "np.ndarray", i: int) -> tuple[dict[int, float], dict[int, float]]:
    n = len(arr)
    slope_before: dict[int, float] = {}
    slope_after: dict[int, float] = {}
    for w in SLOPE_WINDOWS:
        slope_before[w] = _linslope_numpy(arr[max(0, i - w) : i])
        slope_after[w] = _linslope_numpy(arr[i + 1 : min(n, i + 1 + w)])
    return slope_before, slope_after


# ---------------------------------------------------------------------------
# Core detection implementations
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

        pct_before, pct_after = _pct_context_both(values, i, v)
        slope_before, slope_after = _slopes(values, i)
        results.append(
            Extremum(
                index=i,
                value=v,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_before=pct_before,
                pct_after=pct_after,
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
        pct_before, pct_after = _pct_context_both_numpy(arr, i, fv)
        slope_before, slope_after = _slopes_numpy(arr, i)
        results.append(
            Extremum(
                index=i,
                value=fv,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_before=pct_before,
                pct_after=pct_after,
                slope_before=slope_before,
                slope_after=slope_after,
            )
        )

    return results
