"""
Empirical indicator discriminability analysis.

For each of ~50 technical indicators, measures how much the indicator
value at confirmed reversal candles differs from the value at all other
candles. Uses Mann-Whitney U + rank-biserial correlation so no
normality assumption is needed.

Key insight: our detected extrema ARE the ground-truth labels. Higher
LoE (level_of_extremity) and L1 confluence = higher confidence that
a candle is a genuine pivot. We can see if effect size grows with
reversal quality.

Run with:
    python scripts/analyze_extrema_indicators.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from dataclasses import dataclass, field

import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

logging.basicConfig(level=logging.WARNING)

# ---- Direct module load (bypass sqlalchemy-dependent __init__) -----------

def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

_le = _load_module(
    "Fast_Swarm.utilities.local_extrema",
    SRC_ROOT / "Fast_Swarm" / "utilities" / "local_extrema.py",
)
make_exp_windows = _le.make_exp_windows
find_local_extrema = _le.find_local_extrema

try:
    import yfinance as yf
except ImportError:
    sys.exit("pip install yfinance")

# -------------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------------

ASSETS = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD"}
TF_CONFIG = {
    "1d":  ("1d",  "6mo"),
    "1h":  ("1h",  "6mo"),
    "30m": ("30m", "60d"),
    "15m": ("15m", "60d"),
}
TF_MINUTES = {"15m": 15, "30m": 30, "1h": 60, "1d": 1440}
DETECTION_WINDOW = 3
TARGET_DAYS = 100.0
TOP_N = 20      # show top N indicators in each section
MIN_N_EXTREMA = 15  # skip analysis if fewer extrema in group

# -------------------------------------------------------------------------
# Indicator computation
# -------------------------------------------------------------------------

def _ewm_rma(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing (RMA) -- used by RSI, ATR, ADX."""
    return series.ewm(com=period - 1, min_periods=period, adjust=False).mean()


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add ~55 indicator columns to a OHLCV DataFrame.
    All price-based indicators are either already 0-100 scaled or
    are expressed as % of price, making cross-TF pooling valid.
    """
    c = df["close"]
    h = df["high"]
    l = df["low"]
    o = df["open"]
    v = df["volume"]

    # True Range
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)

    # ---- RSI ----
    for p in [7, 9, 14, 21]:
        delta = c.diff()
        gain = _ewm_rma(delta.clip(lower=0), p)
        loss = _ewm_rma((-delta).clip(lower=0), p)
        rs = gain / loss.replace(0.0, np.nan)
        df[f"rsi_{p}"] = 100.0 - (100.0 / (1.0 + rs))

    # ---- Stochastic ----
    for k_p, d_p in [(5, 3), (14, 3)]:
        lo = l.rolling(k_p).min()
        hi = h.rolling(k_p).max()
        k = 100.0 * (c - lo) / (hi - lo).replace(0.0, np.nan)
        df[f"stoch_k_{k_p}"] = k
        df[f"stoch_d_{k_p}"] = k.rolling(d_p).mean()

    # ---- Williams %R ----
    for p in [14, 21]:
        hi = h.rolling(p).max()
        lo = l.rolling(p).min()
        df[f"wR_{p}"] = -100.0 * (hi - c) / (hi - lo).replace(0.0, np.nan)

    # ---- CCI ----
    for p in [14, 20]:
        tp = (h + l + c) / 3.0
        sma_tp = tp.rolling(p).mean()
        mad = tp.rolling(p).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        df[f"cci_{p}"] = (tp - sma_tp) / (0.015 * mad.replace(0.0, np.nan))

    # ---- MACD ----
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    sig = macd.ewm(span=9, adjust=False).mean()
    df["macd_pct"]    = macd / c                 # normalized by price
    df["macd_sig_pct"]= sig / c
    df["macd_hist_pct"]= (macd - sig) / c

    # ---- ATR (% of price) ----
    for p in [7, 14, 20]:
        df[f"atr_{p}_pct"] = _ewm_rma(tr, p) / c

    # ---- Bollinger Bands ----
    for p in [14, 20]:
        sma = c.rolling(p).mean()
        std = c.rolling(p).std()
        upper = sma + 2.0 * std
        lower = sma - 2.0 * std
        bw = upper - lower
        df[f"bb_pct_{p}"]   = (c - lower) / bw.replace(0.0, np.nan)   # 0=lower 1=upper
        df[f"bb_bw_{p}"]    = bw / sma.replace(0.0, np.nan)            # bandwidth %

    # ---- EMA distance (% from price) ----
    for p in [7, 14, 20, 50, 100]:
        ema = c.ewm(span=p, adjust=False).mean()
        df[f"ema_dist_{p}"] = (c - ema) / ema.replace(0.0, np.nan)

    # ---- SMA distance ----
    for p in [20, 50]:
        sma = c.rolling(p).mean()
        df[f"sma_dist_{p}"] = (c - sma) / sma.replace(0.0, np.nan)

    # ---- ROC ----
    for p in [3, 5, 10, 20]:
        df[f"roc_{p}"] = c.pct_change(p)

    # ---- ADX / DI ----
    dm_pos_raw = h.diff()
    dm_neg_raw = -l.diff()
    dm_pos = dm_pos_raw.where((dm_pos_raw > dm_neg_raw) & (dm_pos_raw > 0), 0.0)
    dm_neg = dm_neg_raw.where((dm_neg_raw > dm_pos_raw) & (dm_neg_raw > 0), 0.0)
    atr14 = _ewm_rma(tr, 14)
    di_pos = 100.0 * _ewm_rma(dm_pos, 14) / atr14.replace(0.0, np.nan)
    di_neg = 100.0 * _ewm_rma(dm_neg, 14) / atr14.replace(0.0, np.nan)
    dx = 100.0 * (di_pos - di_neg).abs() / (di_pos + di_neg).replace(0.0, np.nan)
    df["adx_14"]    = _ewm_rma(dx, 14)
    df["di_plus"]   = di_pos
    df["di_minus"]  = di_neg
    df["di_diff"]   = di_pos - di_neg   # sign tells trend direction

    # ---- Volume ratio ----
    for p in [5, 10, 20]:
        vol_ma = v.rolling(p).mean()
        df[f"vol_ratio_{p}"] = v / vol_ma.replace(0.0, np.nan)

    # ---- OBV normalized ----
    direction = np.sign(c.diff()).fillna(0.0)
    obv_raw = (direction * v).cumsum()
    obv_sma = obv_raw.rolling(20).mean()
    df["obv_dist_20"] = (obv_raw - obv_sma) / obv_sma.abs().replace(0.0, np.nan)

    # ---- MFI ----
    tp_mfi = (h + l + c) / 3.0
    mf = tp_mfi * v
    for p in [14]:
        pos_mf = mf.where(tp_mfi > tp_mfi.shift(1), 0.0).rolling(p).sum()
        neg_mf = mf.where(tp_mfi <= tp_mfi.shift(1), 0.0).rolling(p).sum()
        mfr = pos_mf / neg_mf.replace(0.0, np.nan)
        df[f"mfi_{p}"] = 100.0 - (100.0 / (1.0 + mfr))

    # ---- Historical volatility ----
    log_ret = np.log(c / c.shift(1))
    for p in [10, 20]:
        df[f"hv_{p}"] = log_ret.rolling(p).std() * np.sqrt(p) * 100.0  # annualized %

    # ---- Candle structure ----
    total_range = (h - l).replace(0.0, np.nan)
    body_top    = pd.concat([c, o], axis=1).max(axis=1)
    body_bot    = pd.concat([c, o], axis=1).min(axis=1)
    df["wick_upper"] = (h - body_top) / total_range
    df["wick_lower"] = (body_bot - l) / total_range
    df["body_ratio"] = (c - o).abs() / total_range
    df["gap_pct"]    = (o - c.shift(1)) / c.shift(1)

    # ---- Rate of change in ATR (volatility expansion/contraction) ----
    df["atr_roc_5"] = df["atr_14_pct"].pct_change(5)

    # ---- Motion derivatives (exact replication of motion_derivative_service.py) ----
    # velocity = first difference of close (price units per bar)
    # acceleration = second difference (change in velocity per bar)
    # jerk = third difference (change in acceleration per bar)
    # All z-scored against prior 21-bar window (not including current value),
    # matching compute_zscore(values[:-1], values[-1]) in the service.
    def _rzsc(s: pd.Series, w: int = 21) -> pd.Series:
        mu = s.shift(1).rolling(w, min_periods=w).mean()
        sg = s.shift(1).rolling(w, min_periods=w).std()
        return (s - mu) / sg.replace(0.0, np.nan)

    close_vel  = c.diff(1)
    close_acc  = close_vel.diff(1)
    close_jerk = close_acc.diff(1)
    df["close_vel_z"]  = _rzsc(close_vel)
    df["close_acc_z"]  = _rzsc(close_acc)
    df["close_jerk_z"] = _rzsc(close_jerk)

    # Raw normalized versions (% per bar) -- also interesting
    df["close_vel_pct"]  = close_vel / c.shift(1).replace(0.0, np.nan)
    df["close_acc_pct"]  = close_acc / c.shift(2).replace(0.0, np.nan)

    # ADX derivatives -- same pattern applied to ADX(14)
    adx_vel  = df["adx_14"].diff(1)
    adx_acc  = adx_vel.diff(1)
    adx_jerk = adx_acc.diff(1)
    df["adx_vel_z"]  = _rzsc(adx_vel)
    df["adx_acc_z"]  = _rzsc(adx_acc)
    df["adx_jerk_z"] = _rzsc(adx_jerk)

    # Combined regime signals (binary 0/1) -- the actual bear protection triggers
    acc_z      = df["close_acc_z"]
    adx_jerk_z = df["adx_jerk_z"]
    vel_z      = df["close_vel_z"]
    df["defensive_trigger"] = (
        (acc_z < -1.5) & (adx_jerk_z < -0.5)
    ).astype(float)
    df["aggressive_trigger"] = (
        (vel_z < -0.5) & (acc_z > 1.5)
    ).astype(float)

    return df


INDICATOR_COLS: list[str] = []  # filled after first compute_indicators call


# -------------------------------------------------------------------------
# Data fetching
# -------------------------------------------------------------------------

def fetch_ohlcv(ticker_sym: str) -> dict[str, pd.DataFrame]:
    """Return {tf: DataFrame(open,high,low,close,volume,ts)}."""
    out: dict[str, pd.DataFrame] = {}
    for tf, (interval, period) in TF_CONFIG.items():
        try:
            hist = yf.Ticker(ticker_sym).history(interval=interval, period=period, auto_adjust=True)
        except Exception as e:
            print(f"  WARNING {ticker_sym} {tf}: {e}")
            continue
        if hist.empty:
            continue
        hist = hist.dropna(subset=["Close"])
        df = pd.DataFrame({
            "open":   hist["Open"].values,
            "high":   hist["High"].values,
            "low":    hist["Low"].values,
            "close":  hist["Close"].values,
            "volume": hist["Volume"].values,
        })
        ts_list = []
        for idx in hist.index:
            dt = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else datetime.utcfromtimestamp(float(idx))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ts_list.append(dt)
        df["ts"] = ts_list
        out[tf] = df
        print(f"  {tf}: {len(df)} bars  [{ts_list[0].date()} .. {ts_list[-1].date()}]")
    return out


# -------------------------------------------------------------------------
# Extrema detection (Stage 0 + L1 quick estimation)
# -------------------------------------------------------------------------

def detect_extrema(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """
    Return DataFrame of (ts, kind, loe, l1_raw) for detected extrema.
    l1_raw = 1 here; real L1 requires cross-TF alignment (skipped for speed).
    """
    mins = TF_MINUTES[tf]
    windows = make_exp_windows(mins, TARGET_DAYS)
    closes = df["close"].tolist()
    raw = find_local_extrema(closes, window=DETECTION_WINDOW, pct_windows=windows, slope_windows=windows)

    rows = []
    ts_list = df["ts"].tolist()
    n_bars = len(df)
    for ex in raw:
        loe = ex.run_before  # lookahead-safe: run_before only; run_after fills in retrospectively
        # detection_idx: the bar at which we KNOW this is an extremum in real-time.
        # Two-sided detection requires DETECTION_WINDOW bars after the pivot, so the
        # signal cannot fire until DETECTION_WINDOW bars later.  Labelling the pivot
        # bar (idx) in the indicator matrix would read values not yet observable --
        # the second form of lookahead after run_after.
        detection_idx = min(ex.index + DETECTION_WINDOW, n_bars - 1)
        rows.append({
            "ts":            ts_list[ex.index],
            "idx":           ex.index,           # actual pivot bar (for reference)
            "detection_idx": detection_idx,      # bar when signal fires in real-time
            "kind":          ex.kind,
            "loe":           loe,
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["ts", "idx", "detection_idx", "kind", "loe"]
    )


# -------------------------------------------------------------------------
# Build feature matrix
# -------------------------------------------------------------------------

def build_feature_matrix(
    df_with_indicators: pd.DataFrame,
    extrema_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Join indicator DataFrame with extrema labels.
    Returns df with added columns: is_max, is_min, loe.
    """
    df = df_with_indicators.copy()
    df["is_max"] = False
    df["is_min"]  = False
    df["loe"]     = 0

    if extrema_df.empty:
        return df

    # Index-based join: use detection_idx (= pivot_idx + DETECTION_WINDOW) so that
    # the indicator values we measure are what a real-time system would observe at
    # the moment the extremum is first confirmed -- not the pivot bar itself.
    for _, row in extrema_df.iterrows():
        idx = int(row.get("detection_idx", row["idx"]))
        if idx >= len(df):
            continue
        if row["kind"] == "max":
            df.at[idx, "is_max"] = True
        else:
            df.at[idx, "is_min"] = True
        df.at[idx, "loe"] = int(row["loe"])

    return df


# -------------------------------------------------------------------------
# Statistical analysis
# -------------------------------------------------------------------------

def rank_biserial(U: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation: +1 = group1 always higher, -1 = always lower."""
    return float(1.0 - 2.0 * U / (n1 * n2))


@dataclass
class IndicatorResult:
    indicator: str
    effect: float       # rank-biserial r (signed)
    abs_effect: float
    p_value: float
    n_extrema: int
    pct_at_extrema: float   # median percentile rank at extrema (0-100)
    pct_at_rest: float      # median percentile rank at non-extrema


def analyze(
    pooled: pd.DataFrame,
    kind: str,
    min_loe: int = 0,
) -> list[IndicatorResult]:
    """
    pooled: all (asset, tf) rows concatenated, with 'pct_rank_<col>' columns.
    kind: 'max' or 'min'
    """
    global INDICATOR_COLS

    if kind == "max":
        extrema_mask = pooled["is_max"] & (pooled["loe"] >= min_loe)
    else:
        extrema_mask = pooled["is_min"] & (pooled["loe"] >= min_loe)

    results: list[IndicatorResult] = []

    for col in INDICATOR_COLS:
        pct_col = f"pct_{col}"
        if pct_col not in pooled.columns:
            continue

        valid = pooled[pct_col].notna()
        ext_vals = pooled.loc[extrema_mask & valid, pct_col].values
        rest_vals = pooled.loc[~extrema_mask & valid, pct_col].values

        if len(ext_vals) < MIN_N_EXTREMA or len(rest_vals) < 50:
            continue

        try:
            U, p = mannwhitneyu(ext_vals, rest_vals, alternative="two-sided")
            r = rank_biserial(U, len(ext_vals), len(rest_vals))
            results.append(IndicatorResult(
                indicator=col,
                effect=r,
                abs_effect=abs(r),
                p_value=p,
                n_extrema=len(ext_vals),
                pct_at_extrema=float(np.median(ext_vals)),
                pct_at_rest=float(np.median(rest_vals)),
            ))
        except Exception:
            continue

    return sorted(results, key=lambda x: -x.abs_effect)


# -------------------------------------------------------------------------
# Output helpers
# -------------------------------------------------------------------------

def _pval_str(p: float) -> str:
    if p < 0.001:
        return "<0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.3f}"


def _direction(r: float, kind: str) -> str:
    if kind == "max":
        return "HIGH at peaks " if r > 0 else "low  at peaks "
    return "low  at troughs" if r < 0 else "HIGH at troughs"


def print_analysis(
    results: list[IndicatorResult],
    title: str,
    kind: str,
    n: int = TOP_N,
) -> None:
    sep = "=" * 90
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print(f"  {'Rank':<5} {'Indicator':<22} {'Effect':>7} {'p-value':>8} "
          f"{'At pivot':>9} {'At rest':>9}  {'Interpretation'}")
    print(f"  {'-'*5} {'-'*22} {'-'*7} {'-'*8} {'-'*9} {'-'*9}  {'-'*20}")
    sig_count = 0
    for i, r in enumerate(results[:n], 1):
        sig = "*" if r.p_value < 0.05 else " "
        print(
            f"  {i:<5} {r.indicator:<22} {r.effect:>+7.3f} {_pval_str(r.p_value):>8} "
            f"  {r.pct_at_extrema:>6.1f}p   {r.pct_at_rest:>6.1f}p  "
            f"{sig} {_direction(r.effect, kind)}"
        )
        if r.p_value < 0.05:
            sig_count += 1
    print(f"\n  {sig_count}/{min(n, len(results))} shown are significant (p<0.05). "
          f"Total indicators analyzed: {len(results)}")
    print(f"  (pXX = percentile rank within asset+TF group -- 50p = median candle)")


def print_loe_scaling(
    pooled: pd.DataFrame,
    top_indicators: list[str],
    kind: str,
    tiers: list[int],
) -> None:
    """Show how effect size grows with LoE for the top indicators."""
    sep = "=" * 90
    print(f"\n{sep}")
    print(f"  EFFECT SIZE BY LOE TIER -- {kind.upper()} -- top indicators")
    print(sep)

    header = f"  {'Indicator':<22}"
    for t in tiers:
        header += f"  LoE>={t}(r)"
    header += "  Interpretation"
    print(header)
    print(f"  {'-'*22}" + "  " + "  ".join([f"{'---':>9}"] * len(tiers)))

    for col in top_indicators:
        pct_col = f"pct_{col}"
        if pct_col not in pooled.columns:
            continue
        line = f"  {col:<22}"
        prev_r = None
        for t in tiers:
            if kind == "max":
                mask = pooled["is_max"] & (pooled["loe"] >= t)
            else:
                mask = pooled["is_min"] & (pooled["loe"] >= t)
            rest_mask = ~mask
            valid = pooled[pct_col].notna()
            ext = pooled.loc[mask & valid, pct_col].values
            rst = pooled.loc[rest_mask & valid, pct_col].values
            if len(ext) < MIN_N_EXTREMA:
                line += f"  {'n/a':>9}"
                continue
            try:
                U, p = mannwhitneyu(ext, rst, alternative="two-sided")
                r = rank_biserial(U, len(ext), len(rst))
                arrow = ""
                if prev_r is not None:
                    arrow = " ^" if abs(r) > abs(prev_r) + 0.02 else (" v" if abs(r) < abs(prev_r) - 0.02 else "  ")
                line += f"  {r:>+8.3f}{arrow}"
                prev_r = r
            except Exception:
                line += f"  {'err':>9}"
        print(line)


def print_noise_floor(results: list[IndicatorResult], kind: str) -> None:
    """Show bottom-ranked indicators -- these are NOT predictive."""
    print(f"\n  Bottom 10 (lowest effect -- least predictive of {kind} reversals):")
    print(f"  {'Indicator':<22} {'Effect':>7} {'p-value':>8}")
    for r in results[-10:]:
        print(f"  {r.indicator:<22} {r.effect:>+7.3f} {_pval_str(r.p_value):>8}")


# -------------------------------------------------------------------------
# Main
# -------------------------------------------------------------------------

def main() -> None:
    sep = "=" * 90
    print(f"\n{sep}")
    print("  INDICATOR DISCRIMINABILITY -- which indicators separate reversals from noise")
    print(f"{sep}")
    print("  Assets: BTC, ETH, SOL  |  TFs: 15m, 30m, 1h, 1d  |  6 months Yahoo Finance")
    print(f"{sep}")

    # ------------------------------------------------------------------
    # Fetch + compute indicators
    # ------------------------------------------------------------------
    all_frames: list[pd.DataFrame] = []   # one frame per (asset, tf)

    for asset, sym in ASSETS.items():
        print(f"\nFetching {asset}...")
        ohlcv_by_tf = fetch_ohlcv(sym)

        for tf, df in ohlcv_by_tf.items():
            print(f"  Computing indicators for {asset}/{tf}...", end=" ", flush=True)
            df = compute_indicators(df)

            extrema_df = detect_extrema(df, tf)
            df = build_feature_matrix(df, extrema_df)

            df["asset"] = asset
            df["tf"] = tf
            all_frames.append(df)
            print(f"{len(extrema_df)} extrema")

    if not all_frames:
        print("No data. Exiting.")
        return

    # Discover all indicator columns from first frame
    global INDICATOR_COLS
    meta_cols = {"open", "high", "low", "close", "volume", "ts",
                 "is_max", "is_min", "loe", "asset", "tf"}
    INDICATOR_COLS = [c for c in all_frames[0].columns if c not in meta_cols]
    print(f"\nIndicators computed: {len(INDICATOR_COLS)}")

    # ------------------------------------------------------------------
    # Pool all frames, computing percentile rank within each (asset, tf)
    # so RSI on 1h and 1d are on comparable 0-100 scales
    # ------------------------------------------------------------------
    print("Computing percentile ranks within each asset+TF group...")
    processed: list[pd.DataFrame] = []
    for df in all_frames:
        grp = df.copy()
        for col in INDICATOR_COLS:
            if col not in grp.columns:
                continue
            vals = grp[col]
            finite = vals.notna() & np.isfinite(vals)
            pct = pd.Series(np.nan, index=grp.index)
            if finite.sum() > 1:
                ranked = vals[finite].rank(pct=True) * 100.0
                pct[finite] = ranked
            grp[f"pct_{col}"] = pct
        processed.append(grp)

    pooled = pd.concat(processed, ignore_index=True)

    n_max = pooled["is_max"].sum()
    n_min = pooled["is_min"].sum()
    n_total = len(pooled)
    print(f"Pooled: {n_total:,} candles  |  {n_max} MAX extrema  |  {n_min} MIN extrema")

    # ------------------------------------------------------------------
    # Analysis: MAX reversals
    # ------------------------------------------------------------------
    print("\nRunning discriminability analysis...")
    max_results_loe0 = analyze(pooled, "max", min_loe=0)
    max_results_loe2 = analyze(pooled, "max", min_loe=2)
    max_results_loe3 = analyze(pooled, "max", min_loe=3)

    min_results_loe0 = analyze(pooled, "min", min_loe=0)
    min_results_loe2 = analyze(pooled, "min", min_loe=2)
    min_results_loe3 = analyze(pooled, "min", min_loe=3)

    # ------------------------------------------------------------------
    # Print results
    # ------------------------------------------------------------------
    print_analysis(
        max_results_loe0,
        "MAX REVERSALS -- all detected  (any LoE)",
        "max",
    )
    print_analysis(
        max_results_loe2,
        "MAX REVERSALS -- confirmed only (LoE >= 2)",
        "max",
    )
    print_analysis(
        min_results_loe0,
        "MIN REVERSALS -- all detected  (any LoE)",
        "min",
    )
    print_analysis(
        min_results_loe2,
        "MIN REVERSALS -- confirmed only (LoE >= 2)",
        "min",
    )

    # ------------------------------------------------------------------
    # LoE scaling: does effect size increase with reversal quality?
    # ------------------------------------------------------------------
    top_max = [r.indicator for r in max_results_loe0[:12]]
    top_min = [r.indicator for r in min_results_loe0[:12]]

    print_loe_scaling(pooled, top_max, "max", tiers=[0, 1, 2, 3])
    print_loe_scaling(pooled, top_min, "min", tiers=[0, 1, 2, 3])

    # ------------------------------------------------------------------
    # Noise floor: what's NOT predictive
    # ------------------------------------------------------------------
    print_noise_floor(max_results_loe0, "max")
    print_noise_floor(min_results_loe0, "min")

    # ------------------------------------------------------------------
    # Symmetric indicators (predict both MAX and MIN)
    # ------------------------------------------------------------------
    print(f"\n{sep}")
    print("  SYMMETRIC INDICATORS -- predictive for BOTH max and min reversals")
    print(sep)
    max_map = {r.indicator: r for r in max_results_loe0}
    min_map = {r.indicator: r for r in min_results_loe0}
    sym: list[tuple[str, float, float]] = []
    for ind, mx in max_map.items():
        mn = min_map.get(ind)
        if mn is None:
            continue
        # Symmetric = large |effect| for both, but opposite signs
        if mx.p_value < 0.05 and mn.p_value < 0.05:
            sym_score = (mx.abs_effect + mn.abs_effect) / 2.0
            sym.append((ind, sym_score, mx.effect, mn.effect))
    sym.sort(key=lambda x: -x[1])
    print(f"  {'Indicator':<22} {'Avg|effect|':>11} {'At MAX':>8} {'At MIN':>8}  Interpretation")
    print(f"  {'-'*22} {'-'*11} {'-'*8} {'-'*8}  {'-'*30}")
    for ind, sc, mx_r, mn_r in sym[:15]:
        # ideal: mx_r > 0 (high at peaks) and mn_r < 0 (low at troughs)
        interp = ""
        if mx_r > 0 and mn_r < 0:
            interp = "overbought/oversold oscillator"
        elif mx_r < 0 and mn_r > 0:
            interp = "contrarian (low at peak, high at trough)"
        else:
            interp = "complex relationship"
        print(f"  {ind:<22} {sc:>11.3f} {mx_r:>+8.3f} {mn_r:>+8.3f}  {interp}")

    print(f"\n{sep}")
    print("  Done.")
    print(f"{sep}\n")


if __name__ == "__main__":
    main()
