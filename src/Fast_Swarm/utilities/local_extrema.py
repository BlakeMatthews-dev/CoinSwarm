"""
Local extrema detection with ranking metrics, single- and multi-timeframe.

Single-TF:
    find_local_extrema(values, window=5, min_prominence=0.0,
                       pct_windows=None, slope_windows=None)

    Returns list[Extremum], each carrying:
      run_before      -- consecutive same-direction closes leading into the pivot
      run_after       -- consecutive reversal closes immediately out of the pivot
      pct_before      -- PctContext(above, below) over same-TF bars before pivot
      pct_after       -- PctContext(above, below) over same-TF bars after pivot
      slope_before    -- {window: normalized linear slope of N bars before}
      slope_after     -- {window: normalized linear slope of N bars after}
      r2_before       -- {window: R-squared of slope fit, N bars before}
      r2_after        -- {window: R-squared of slope fit, N bars after}

Multi-TF:
    find_multi_tf_extrema(series_by_tf, tf_minutes, ...)

    When tf_minutes is supplied, windows are generated automatically per TF
    via make_exp_windows(minutes_per_bar, target_days) so that each TF's
    windows cover the same real-time span regardless of bar size.

    Each Extremum also gains:
      sub_tf_before[sub_label] -- PctContext using sub-TF candles inside the
                                   N parent-TF bars before this pivot
      sub_tf_after[sub_label]  -- same, for N bars after

Exponential window generation:
    make_exp_windows(minutes_per_bar, target_days=10.0)
    -> (2, 4, 8, ..., 2^k) where 2^k is the first power of 2 (in bars) whose
    real-time span >= target_days.

    Example spans to cover 10 days:
      1m  -> 14 windows  (2..16384)
      5m  -> 12 windows  (2..4096)
      15m -> 10 windows  (2..1024)
      30m ->  9 windows  (2..512)
      1h  ->  8 windows  (2..256)
      4h  ->  6 windows  (2..64)
      1d  ->  4 windows  (2..16)
"""

import logging
import math
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Fallback constants used when tf_minutes is not supplied.
_DEFAULT_WINDOWS: tuple[int, ...] = (2, 4, 8, 16, 32, 64, 128, 256)

try:
    import numpy as np

    _HAS_NUMPY = True
except ImportError:
    _HAS_NUMPY = False


# ---------------------------------------------------------------------------
# Window generation
# ---------------------------------------------------------------------------


def make_exp_windows(
    minutes_per_bar: int,
    target_days: float = 10.0,
) -> tuple[int, ...]:
    """
    Generate exponentially increasing bar-count windows (powers of 2) such
    that the largest window covers at least target_days of real time.

    Args:
        minutes_per_bar: Bar duration in minutes (1 for 1m, 60 for 1h, etc.).
        target_days: Desired maximum lookback/lookforward in calendar days.

    Returns:
        Tuple of window sizes: (2, 4, 8, ..., 2^k) where
        2^k * minutes_per_bar >= target_days * 1440.
    """
    target_minutes = target_days * 24 * 60
    k_max = math.ceil(math.log2(max(target_minutes / minutes_per_bar, 2)))
    return tuple(2**k for k in range(1, k_max + 1))


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class PctContext:
    """Percentile bands for a contiguous candle segment relative to a value."""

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

    # Same-TF percentile context. Windows keyed by bar count.
    pct_before: PctContext = field(default_factory=PctContext)
    pct_after: PctContext = field(default_factory=PctContext)

    # Cross-TF percentile context (populated by find_multi_tf_extrema + tf_minutes).
    # sub_tf_before["30m"].above[5] = fraction of (5 * ratio) thirty-min closes
    # inside the 5 parent-TF bars before this pivot that exceed the pivot value.
    sub_tf_before: dict[str, PctContext] = field(default_factory=dict)
    sub_tf_after: dict[str, PctContext] = field(default_factory=dict)

    # Linear regression slope of the N bars before / after the pivot,
    # normalized by the extremum value (%/candle). Keyed by bar count.
    slope_before: dict[int, float] = field(default_factory=dict)
    slope_after: dict[int, float] = field(default_factory=dict)

    # R-squared of the OLS fit for each window. 1.0 = clean trend, 0 = noise.
    r2_before: dict[int, float] = field(default_factory=dict)
    r2_after: dict[int, float] = field(default_factory=dict)


@dataclass
class MultiTFExtremum:
    """
    Ranking context for a single temporal position across multiple timeframes.

    confluence counts how many TFs detected an extremum at this position.
    Higher confluence => more significant pivot for ranking purposes.
    """

    kind: str  # 'min' or 'max'
    by_tf: dict[str, Extremum | None] = field(default_factory=dict)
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
    pct_windows: tuple[int, ...] | None = None,
    slope_windows: tuple[int, ...] | None = None,
) -> list[Extremum]:
    """
    Detect local minima and maxima in a single timeframe series.

    Args:
        values: Ordered closes (oldest first, newest last).
        window: Bars on each side that must be strictly lower (max) or
                higher (min) than the candidate point.
        min_prominence: Minimum absolute gap between the extremum and its
                        closest neighbour. 0 disables the filter.
        pct_windows: Bar-count windows for pct_before / pct_after.
                     Defaults to _DEFAULT_WINDOWS. Use make_exp_windows() to
                     generate TF-appropriate windows.
        slope_windows: Bar-count windows for slope_before / slope_after.
                       Defaults to _DEFAULT_WINDOWS.

    Returns:
        List of Extremum sorted by index.

    Detection lag: two-sided confirmation requires `window` bars on EACH side,
    so bar i cannot be labelled an extremum until bar i+window closes.
    The last `window` bars in `values` are never returned.  Callers that map
    extrema to real-time indicator observations should read the indicator at
    index i+window (the detection bar), not index i (the pivot bar).
    """
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    if not values:
        return []
    if len(values) < 2 * window + 1:
        return []

    pw = pct_windows if pct_windows is not None else _DEFAULT_WINDOWS
    sw = slope_windows if slope_windows is not None else _DEFAULT_WINDOWS

    if _HAS_NUMPY:
        return _find_extrema_numpy(values, window, min_prominence, pw, sw)
    return _find_extrema_pure(values, window, min_prominence, pw, sw)


def find_local_minima(
    values: list[float],
    window: int = 5,
    min_prominence: float = 0.0,
    pct_windows: tuple[int, ...] | None = None,
    slope_windows: tuple[int, ...] | None = None,
) -> list[Extremum]:
    """Return only local minima from find_local_extrema."""
    return [
        e
        for e in find_local_extrema(values, window, min_prominence, pct_windows, slope_windows)
        if e.kind == "min"
    ]


def find_local_maxima(
    values: list[float],
    window: int = 5,
    min_prominence: float = 0.0,
    pct_windows: tuple[int, ...] | None = None,
    slope_windows: tuple[int, ...] | None = None,
) -> list[Extremum]:
    """Return only local maxima from find_local_extrema."""
    return [
        e
        for e in find_local_extrema(values, window, min_prominence, pct_windows, slope_windows)
        if e.kind == "max"
    ]


def find_multi_tf_extrema(
    series_by_tf: dict[str, list[float]],
    window: int = 5,
    min_prominence: float = 0.0,
    window_by_tf: dict[str, int] | None = None,
    tf_minutes: dict[str, int] | None = None,
    target_days: float = 10.0,
) -> dict[str, list[Extremum]]:
    """
    Run find_local_extrema independently on each timeframe series, generating
    TF-appropriate exponential windows when tf_minutes is supplied.

    Args:
        series_by_tf: {"1m": [...], "5m": [...], "15m": [...], "30m": [...],
                       "1h": [...], "4h": [...], "1d": [...]}.
        window: Default detection window for every TF.
        min_prominence: Passed to find_local_extrema for every TF.
        window_by_tf: Per-TF detection window overrides.
        tf_minutes: Minutes per bar for each TF, e.g.
                    {"1m": 1, "5m": 5, "15m": 15, "30m": 30,
                     "1h": 60, "4h": 240, "1d": 1440}.
                    Drives both per-TF pct/slope window generation and
                    cross-TF sub_tf_before / sub_tf_after enrichment.
        target_days: Real-time span the largest window should cover.
                     Default 10 days.

    Returns:
        {tf_label: [Extremum, ...]} with sub_tf_before / sub_tf_after
        populated for every smaller TF when tf_minutes is supplied.
    """
    overrides = window_by_tf or {}
    results: dict[str, list[Extremum]] = {}

    for label, values in series_by_tf.items():
        w = overrides.get(label, window)
        if tf_minutes and label in tf_minutes:
            ew = make_exp_windows(tf_minutes[label], target_days)
            extrema = find_local_extrema(values, w, min_prominence, ew, ew)
        else:
            extrema = find_local_extrema(values, w, min_prominence)
        results[label] = extrema

    if tf_minutes:
        _enrich_sub_tf_pct(results, series_by_tf, tf_minutes, target_days)

    return results


# ---------------------------------------------------------------------------
# Cross-TF enrichment
# ---------------------------------------------------------------------------


def _enrich_sub_tf_pct(
    results: dict[str, list[Extremum]],
    series_by_tf: dict[str, list[float]],
    tf_minutes: dict[str, int],
    target_days: float,
) -> None:
    """Mutate each Extremum to add sub_tf_before / sub_tf_after."""
    for parent_label, extrema in results.items():
        parent_mins = tf_minutes.get(parent_label)
        if parent_mins is None or not extrema:
            continue

        # Windows in parent-bar units for the sub-TF pct computation.
        parent_windows = make_exp_windows(parent_mins, target_days)

        for sub_label, sub_series in series_by_tf.items():
            sub_mins = tf_minutes.get(sub_label)
            if sub_mins is None or sub_mins >= parent_mins:
                continue

            ratio = parent_mins // sub_mins
            if ratio < 1:
                continue

            n_sub = len(sub_series)
            for ex in extrema:
                i = ex.index
                v = ex.value
                b_above: dict[int, float] = {}
                b_below: dict[int, float] = {}
                a_above: dict[int, float] = {}
                a_below: dict[int, float] = {}

                for w in parent_windows:
                    sub_end_b = i * ratio
                    sub_start_b = max(0, (i - w) * ratio)
                    seg_b = [x for x in sub_series[sub_start_b:sub_end_b] if x is not None]
                    n_b = len(seg_b)
                    b_above[w] = sum(1 for x in seg_b if x > v) / n_b if n_b else 0.0
                    b_below[w] = sum(1 for x in seg_b if x < v) / n_b if n_b else 0.0

                    sub_start_a = (i + 1) * ratio
                    sub_end_a = min(n_sub, (i + 1 + w) * ratio)
                    seg_a = [x for x in sub_series[sub_start_a:sub_end_a] if x is not None]
                    n_a = len(seg_a)
                    a_above[w] = sum(1 for x in seg_a if x > v) / n_a if n_a else 0.0
                    a_below[w] = sum(1 for x in seg_a if x < v) / n_a if n_a else 0.0

                ex.sub_tf_before[sub_label] = PctContext(above=b_above, below=b_below)
                ex.sub_tf_after[sub_label] = PctContext(above=a_above, below=a_below)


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
    values: list[float], i: int, v: float, windows: tuple[int, ...]
) -> tuple[PctContext, PctContext]:
    n = len(values)
    b_above: dict[int, float] = {}
    b_below: dict[int, float] = {}
    a_above: dict[int, float] = {}
    a_below: dict[int, float] = {}

    for w in windows:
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
    arr: "np.ndarray", i: int, v: float, windows: tuple[int, ...]
) -> tuple[PctContext, PctContext]:
    n = len(arr)
    b_above: dict[int, float] = {}
    b_below: dict[int, float] = {}
    a_above: dict[int, float] = {}
    a_below: dict[int, float] = {}

    for w in windows:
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


def _linreg_pure(segment: list[float]) -> tuple[float, float]:
    """Return (normalized_slope, r_squared) for segment."""
    n = len(segment)
    if n < 2:
        return 0.0, 0.0
    mean_y = sum(segment) / n
    if mean_y == 0.0:
        return 0.0, 0.0
    mean_x = (n - 1) / 2.0
    ss_xx = sum((idx - mean_x) ** 2 for idx in range(n))
    if ss_xx == 0.0:
        return 0.0, 1.0
    ss_xy = sum((idx - mean_x) * (y - mean_y) for idx, y in enumerate(segment))
    raw_slope = ss_xy / ss_xx
    norm_slope = raw_slope / mean_y

    # R-squared
    ss_tot = sum((y - mean_y) ** 2 for y in segment)
    if ss_tot == 0.0:
        r2 = 1.0
    else:
        y_pred = [mean_y + raw_slope * (idx - mean_x) for idx in range(n)]
        ss_res = sum((y - yp) ** 2 for y, yp in zip(segment, y_pred))
        r2 = max(0.0, 1.0 - ss_res / ss_tot)

    return norm_slope, r2


def _slopes(
    values: list[float], i: int, windows: tuple[int, ...]
) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]:
    """Return (slope_before, slope_after, r2_before, r2_after)."""
    n = len(values)
    slope_before: dict[int, float] = {}
    slope_after: dict[int, float] = {}
    r2_before: dict[int, float] = {}
    r2_after: dict[int, float] = {}
    for w in windows:
        before = [x for x in values[max(0, i - w) : i] if x is not None]
        s, r2 = _linreg_pure(before) if before else (0.0, 0.0)
        slope_before[w] = s
        r2_before[w] = r2

        after = [x for x in values[i + 1 : min(n, i + 1 + w)] if x is not None]
        s, r2 = _linreg_pure(after) if after else (0.0, 0.0)
        slope_after[w] = s
        r2_after[w] = r2
    return slope_before, slope_after, r2_before, r2_after


def _linreg_numpy(seg: "np.ndarray") -> tuple[float, float]:
    """Return (normalized_slope, r_squared) using numpy polyfit."""
    seg = seg[np.isfinite(seg)]
    n = len(seg)
    if n < 2:
        return 0.0, 0.0
    mean_y = float(seg.mean())
    if mean_y == 0.0:
        return 0.0, 0.0
    x = np.arange(n, dtype=float)
    coeffs = np.polyfit(x, seg, 1)
    raw_slope = float(coeffs[0])
    norm_slope = raw_slope / mean_y

    # R-squared
    y_pred = np.polyval(coeffs, x)
    ss_res = float(np.sum((seg - y_pred) ** 2))
    ss_tot = float(np.sum((seg - mean_y) ** 2))
    r2 = max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 0.0 else 1.0

    return norm_slope, r2


def _slopes_numpy(
    arr: "np.ndarray", i: int, windows: tuple[int, ...]
) -> tuple[dict[int, float], dict[int, float], dict[int, float], dict[int, float]]:
    """Return (slope_before, slope_after, r2_before, r2_after)."""
    n = len(arr)
    slope_before: dict[int, float] = {}
    slope_after: dict[int, float] = {}
    r2_before: dict[int, float] = {}
    r2_after: dict[int, float] = {}
    for w in windows:
        s, r2 = _linreg_numpy(arr[max(0, i - w) : i])
        slope_before[w] = s
        r2_before[w] = r2
        s, r2 = _linreg_numpy(arr[i + 1 : min(n, i + 1 + w)])
        slope_after[w] = s
        r2_after[w] = r2
    return slope_before, slope_after, r2_before, r2_after


# ---------------------------------------------------------------------------
# Core detection implementations
# ---------------------------------------------------------------------------


def _find_extrema_pure(
    values: list[float],
    window: int,
    min_prominence: float,
    pct_windows: tuple[int, ...],
    slope_windows: tuple[int, ...],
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

        pct_before, pct_after = _pct_context_both(values, i, v, pct_windows)
        sb, sa, r2b, r2a = _slopes(values, i, slope_windows)
        results.append(
            Extremum(
                index=i,
                value=v,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_before=pct_before,
                pct_after=pct_after,
                slope_before=sb,
                slope_after=sa,
                r2_before=r2b,
                r2_after=r2a,
            )
        )

    return results


def _find_extrema_numpy(
    values: list[float],
    window: int,
    min_prominence: float,
    pct_windows: tuple[int, ...],
    slope_windows: tuple[int, ...],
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
        pct_before, pct_after = _pct_context_both_numpy(arr, i, fv, pct_windows)
        sb, sa, r2b, r2a = _slopes_numpy(arr, i, slope_windows)
        results.append(
            Extremum(
                index=i,
                value=fv,
                kind=kind,
                run_before=_run_before(values, i, kind),
                run_after=_run_after(values, i, kind),
                pct_before=pct_before,
                pct_after=pct_after,
                slope_before=sb,
                slope_after=sa,
                r2_before=r2b,
                r2_after=r2a,
            )
        )

    return results
