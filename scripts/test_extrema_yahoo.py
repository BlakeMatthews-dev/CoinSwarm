"""
Standalone test: local extrema detection + full enrichment pipeline
using Yahoo Finance data for BTC, ETH, SOL (last 6 months).

No database required. Run with:
    python scripts/test_extrema_yahoo.py
"""

from __future__ import annotations

import importlib.util
import sys
import os
import logging
import types
from datetime import datetime, timezone, timedelta
from pathlib import Path
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("test_extrema_yahoo")

# ---------------------------------------------------------------------------
# Load local_extrema directly (bypass the package __init__ which needs sqlalchemy)
# ---------------------------------------------------------------------------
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
PctContext = _le.PctContext

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
try:
    import yfinance as yf
except ImportError:
    sys.exit("yfinance not installed -- run: pip install yfinance")

try:
    import numpy as np
except ImportError:
    sys.exit("numpy not installed -- run: pip install numpy")


# ---------------------------------------------------------------------------
# TF configuration
# ---------------------------------------------------------------------------

TF_MINUTES: dict[str, int] = {
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "1d": 1440,
}

ASSETS = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
}

TF_CONFIG: dict[str, tuple[str, str]] = {
    "1d": ("1d", "6mo"),
    "1h": ("1h", "6mo"),
    "30m": ("30m", "60d"),
    "15m": ("15m", "60d"),
}

TF_ORDER = ["15m", "30m", "1h", "1d"]

DETECTION_WINDOW = 3
TARGET_DAYS = 100.0

ANCHOR_ASSETS = ("BTC", "ETH", "SOL")


# ---------------------------------------------------------------------------
# In-memory data structures
# ---------------------------------------------------------------------------

@dataclass
class RichExtremum:
    asset: str
    timeframe: str
    ts: datetime
    index: int
    kind: str        # 'min' | 'max'
    value: float
    run_before: int = 0
    run_after: int | None = None
    level_of_extremity: int = 0   # run_before only (lookahead-safe)

    # L1 confluence
    l1_confluence: int = 0
    largest_tf: str = ""
    contributing_tfs: list[str] = field(default_factory=list)

    # Slopes + R2
    slope_before: dict[int, float] = field(default_factory=dict)
    slope_after: dict[int, float] = field(default_factory=dict)
    r2_before: dict[int, float] = field(default_factory=dict)
    r2_after: dict[int, float] = field(default_factory=dict)

    # Price distance to next opposite extremum
    price_distance: float | None = None
    price_distance_pct: float | None = None

    # Cross-asset confluence
    l2_confluence: int = 0
    l3_confluence: int = 0

    # Same-TF pct bands (inherited from detection)
    pct_before: object = field(default_factory=PctContext)
    pct_after: object = field(default_factory=PctContext)

    enrich_stage: int = 0


@dataclass
class AssetData:
    asset: str
    closes: dict[str, list[float]]
    timestamps: dict[str, list[datetime]]
    tf_minutes: dict[str, int]


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_asset(ticker_sym: str) -> AssetData | None:
    asset = ticker_sym.split("-")[0]
    closes: dict[str, list[float]] = {}
    timestamps: dict[str, list[datetime]] = {}
    tf_minutes: dict[str, int] = {}

    for tf, (interval, period) in TF_CONFIG.items():
        try:
            hist = yf.Ticker(ticker_sym).history(interval=interval, period=period, auto_adjust=True)
        except Exception as exc:
            print(f"  WARNING: fetch failed for {ticker_sym} {tf}: {exc}")
            continue

        if hist.empty:
            print(f"  WARNING: empty data for {ticker_sym} {tf}")
            continue

        hist = hist.dropna(subset=["Close"])
        close_list = hist["Close"].tolist()
        ts_list: list[datetime] = []
        for idx_ts in hist.index:
            dt = idx_ts.to_pydatetime() if hasattr(idx_ts, "to_pydatetime") else datetime.utcfromtimestamp(float(idx_ts))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            ts_list.append(dt)

        closes[tf] = close_list
        timestamps[tf] = ts_list
        tf_minutes[tf] = TF_MINUTES[tf]
        print(f"  {tf}: {len(close_list)} bars  [{ts_list[0].date()} .. {ts_list[-1].date()}]")

    if not closes:
        return None
    return AssetData(asset=asset, closes=closes, timestamps=timestamps, tf_minutes=tf_minutes)


# ---------------------------------------------------------------------------
# Stage 0 -- detection
# ---------------------------------------------------------------------------

def stage0_detect(data: AssetData) -> dict[str, list[RichExtremum]]:
    tf_map: dict[str, list[RichExtremum]] = {}
    for tf, closes in data.closes.items():
        mins = data.tf_minutes[tf]
        windows = make_exp_windows(mins, TARGET_DAYS)
        raw = find_local_extrema(closes, window=DETECTION_WINDOW, pct_windows=windows, slope_windows=windows)
        ts_list = data.timestamps.get(tf, [])
        rich: list[RichExtremum] = []
        for ex in raw:
            ts = ts_list[ex.index] if ex.index < len(ts_list) else datetime.now(tz=timezone.utc)
            loe = ex.run_before  # lookahead-safe: run_before only; run_after fills in retrospectively
            rich.append(RichExtremum(
                asset=data.asset, timeframe=tf, ts=ts, index=ex.index,
                kind=ex.kind, value=ex.value,
                run_before=ex.run_before, run_after=ex.run_after, level_of_extremity=loe,
                slope_before=ex.slope_before, slope_after=ex.slope_after,
                r2_before=ex.r2_before, r2_after=ex.r2_after,
                pct_before=ex.pct_before, pct_after=ex.pct_after,
                enrich_stage=0,
            ))
        tf_map[tf] = rich
        print(f"  {data.asset}/{tf}: {len(rich)} extrema")
    return tf_map


# ---------------------------------------------------------------------------
# Stage 1 -- L1 confluence
# ---------------------------------------------------------------------------

def _find_nearest(
    extrema: list[RichExtremum],
    ts: datetime,
    kind: str,
    window_seconds: int,
) -> RichExtremum | None:
    threshold = timedelta(seconds=window_seconds)
    best: RichExtremum | None = None
    best_delta = threshold + timedelta(seconds=1)
    for ex in extrema:
        if ex.kind != kind:
            continue
        delta = abs(ex.ts - ts)
        if delta <= threshold and delta < best_delta:
            best = ex
            best_delta = delta
    return best


def stage1_l1_confluence(tf_map: dict[str, list[RichExtremum]], tf_minutes: dict[str, int]) -> None:
    sorted_tfs_by_size = sorted(
        [tf for tf in tf_map if tf in tf_minutes],
        key=lambda tf: tf_minutes[tf],
        reverse=True,
    )

    for tf, exs in tf_map.items():
        tf_mins = tf_minutes.get(tf, 1)
        for ex in exs:
            contributors: list[str] = [tf]
            anchor_tf = tf
            anchor_mins = tf_mins

            for other_tf in sorted_tfs_by_size:
                if other_tf == tf:
                    continue
                other_mins = tf_minutes[other_tf]
                window_secs = max(tf_mins, other_mins) * 60
                match = _find_nearest(tf_map.get(other_tf, []), ex.ts, ex.kind, window_secs)
                if match is not None:
                    contributors.append(other_tf)
                    if other_mins > anchor_mins:
                        anchor_tf = other_tf
                        anchor_mins = other_mins

            # Recount within anchor window
            anchor_window_secs = anchor_mins * 60
            final: list[str] = []
            for ctf in contributors:
                if ctf == tf:
                    final.append(ctf)
                    continue
                match = _find_nearest(tf_map.get(ctf, []), ex.ts, ex.kind, anchor_window_secs)
                if match is not None:
                    final.append(ctf)

            ex.l1_confluence = len(final)
            ex.largest_tf = anchor_tf
            ex.contributing_tfs = sorted(final, key=lambda t: tf_minutes.get(t, 0))
            ex.enrich_stage = 1


# ---------------------------------------------------------------------------
# Stage 2 -- price distance
# ---------------------------------------------------------------------------

def stage2_price_distance(tf_map: dict[str, list[RichExtremum]]) -> None:
    for tf, exs in tf_map.items():
        sorted_exs = sorted(exs, key=lambda e: e.ts)
        for i, ex in enumerate(sorted_exs):
            opposite = "min" if ex.kind == "max" else "max"
            for j in range(i + 1, len(sorted_exs)):
                cand = sorted_exs[j]
                if cand.kind == opposite:
                    ex.price_distance = cand.value - ex.value
                    ex.price_distance_pct = ex.price_distance / ex.value if ex.value != 0.0 else None
                    break
        for ex in exs:
            ex.enrich_stage = 2


# ---------------------------------------------------------------------------
# Stage 3+4 -- L2 / L3 confluence
# ---------------------------------------------------------------------------

def stage3_l2(all_by_asset: dict[str, list[RichExtremum]], tf_minutes: dict[str, int]) -> None:
    for asset, asset_exs in all_by_asset.items():
        for ex in asset_exs:
            tf_mins = tf_minutes.get(ex.timeframe, 1)
            l2 = ex.l1_confluence
            for other_asset, other_exs in all_by_asset.items():
                if other_asset == asset:
                    continue
                match = _find_nearest(other_exs, ex.ts, ex.kind, tf_mins * 60)
                if match is not None:
                    l2 += match.l1_confluence
            ex.l2_confluence = l2
            ex.enrich_stage = 3


def stage4_l3(all_by_asset: dict[str, list[RichExtremum]], tf_minutes: dict[str, int]) -> None:
    for asset, asset_exs in all_by_asset.items():
        for ex in asset_exs:
            tf_mins = tf_minutes.get(ex.timeframe, 1)
            strong = 1 if ex.l1_confluence > 1 else 0
            for other_asset, other_exs in all_by_asset.items():
                if other_asset == asset:
                    continue
                match = _find_nearest(other_exs, ex.ts, ex.kind, tf_mins * 60)
                if match is not None and match.l1_confluence > 1:
                    strong += 1
            ex.l3_confluence = ex.l2_confluence * strong
            ex.enrich_stage = 4


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def _bar(value: float, max_val: float, width: int = 25) -> str:
    if max_val == 0:
        return "." * width
    filled = int(round(abs(value) / max_val * width))
    filled = min(filled, width)
    return "#" * filled + "." * (width - filled)


def _slope_row(slopes: dict[int, float], r2s: dict[int, float]) -> str:
    parts = []
    for w in [2, 4, 8, 16]:
        s = slopes.get(w)
        r2 = r2s.get(w)
        if s is not None:
            parts.append(f"w{w}:{s:+.4f}(r2={r2:.2f})")
    return "  ".join(parts) if parts else "-"


def print_extremum(ex: RichExtremum, rank: int) -> None:
    kind_tag = "MAX" if ex.kind == "max" else "MIN"
    dist_str = ""
    if ex.price_distance is not None and ex.price_distance_pct is not None:
        dist_str = f"  dist={ex.price_distance:+.2f} ({ex.price_distance_pct:+.1%})"
    print(
        f"  #{rank:2d}  {ex.asset:<4s} {ex.timeframe:<4s} {kind_tag}  "
        f"{ex.ts.strftime('%Y-%m-%d %H:%M')}  "
        f"${ex.value:>12,.2f}{dist_str}"
    )
    print(
        f"        L1={ex.l1_confluence}  L2={ex.l2_confluence}  L3={ex.l3_confluence}  "
        f"LoE={ex.level_of_extremity}  "
        f"run_b={ex.run_before}  run_a={ex.run_after}  "
        f"tfs=[{', '.join(ex.contributing_tfs)}]"
    )
    sb_str = _slope_row(ex.slope_before, ex.r2_before)
    sa_str = _slope_row(ex.slope_after, ex.r2_after)
    if sb_str != "-":
        print(f"        slope_before: {sb_str}")
    if sa_str != "-":
        print(f"        slope_after:  {sa_str}")


def print_section(title: str, extrema: list[RichExtremum], n: int = 15) -> None:
    sep = "=" * 88
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    for i, ex in enumerate(extrema[:n], 1):
        print_extremum(ex, i)
        print()


def print_asset_summary(asset: str, extrema: list[RichExtremum]) -> None:
    by_tf: dict[str, list[RichExtremum]] = {}
    for ex in extrema:
        by_tf.setdefault(ex.timeframe, []).append(ex)
    print(f"\n  {asset}")
    for tf in TF_ORDER:
        exs = by_tf.get(tf, [])
        if not exs:
            continue
        mins_list = [e for e in exs if e.kind == "min"]
        maxs_list = [e for e in exs if e.kind == "max"]
        l1_vals = [e.l1_confluence for e in exs]
        avg_l1 = sum(l1_vals) / len(l1_vals) if l1_vals else 0.0
        high_l1 = [e for e in exs if e.l1_confluence >= 2]
        print(
            f"    {tf:<4s}: {len(exs):4d} extrema  "
            f"({len(mins_list)} min / {len(maxs_list)} max)  "
            f"avg_L1={avg_l1:.2f}  high_L1(>=2): {len(high_l1)}"
        )


def print_l1_histogram(all_ex: list[RichExtremum]) -> None:
    counts: dict[int, int] = {}
    for ex in all_ex:
        counts[ex.l1_confluence] = counts.get(ex.l1_confluence, 0) + 1
    max_cnt = max(counts.values()) if counts else 1
    print("\n  L1 Confluence Distribution (all assets, all TFs):")
    for l1 in sorted(counts):
        cnt = counts[l1]
        bar = _bar(cnt, max_cnt, 30)
        print(f"    L1={l1}: {cnt:>5d}  [{bar}]")


def print_price_dist_histogram(all_ex: list[RichExtremum]) -> None:
    pcts = [e.price_distance_pct for e in all_ex if e.price_distance_pct is not None]
    if not pcts:
        return
    buckets: dict[int, int] = {}
    for p in pcts:
        b = int(p * 100 / 5) * 5
        b = max(-50, min(50, b))
        buckets[b] = buckets.get(b, 0) + 1
    max_cnt = max(buckets.values()) if buckets else 1
    print("\n  Price Distance % Histogram (5% buckets, all assets):")
    for b in sorted(buckets):
        cnt = buckets[b]
        bar = _bar(cnt, max_cnt, 30)
        sign = "+" if b >= 0 else ""
        print(f"    {sign}{b:>5d}%  {cnt:>5d}  [{bar}]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    sep88 = "=" * 88
    print(f"\n{sep88}")
    print("  LOCAL EXTREMA  --  BTC / ETH / SOL  --  Yahoo Finance (last 6 months)")
    print(sep88)

    # ------------------------------------------------------------------
    # Fetch data
    # ------------------------------------------------------------------
    asset_data: dict[str, AssetData] = {}
    for asset, ticker_sym in ASSETS.items():
        print(f"\nFetching {asset} ({ticker_sym})...")
        ad = fetch_asset(ticker_sym)
        if ad is not None:
            asset_data[asset] = ad

    if not asset_data:
        print("No data fetched. Exiting.")
        return

    # ------------------------------------------------------------------
    # Stage 0: detect per asset
    # ------------------------------------------------------------------
    print("\n--- Stage 0: Detection ---")
    # {asset -> {tf -> [RichExtremum]}}
    all_tf_maps: dict[str, dict[str, list[RichExtremum]]] = {}
    for asset, ad in asset_data.items():
        print(f"\n{asset}:")
        all_tf_maps[asset] = stage0_detect(ad)

    # ------------------------------------------------------------------
    # Stage 1: L1 confluence per asset
    # ------------------------------------------------------------------
    print("\n--- Stage 1: L1 Confluence ---")
    for asset, tf_map in all_tf_maps.items():
        tf_minutes = asset_data[asset].tf_minutes
        stage1_l1_confluence(tf_map, tf_minutes)
        total = sum(len(v) for v in tf_map.values())
        high = sum(1 for exs in tf_map.values() for e in exs if e.l1_confluence >= 2)
        print(f"  {asset}: {total} extrema, {high} with L1>=2")

    # ------------------------------------------------------------------
    # Stage 2: price distance
    # ------------------------------------------------------------------
    print("\n--- Stage 2: Price Distance ---")
    for asset, tf_map in all_tf_maps.items():
        stage2_price_distance(tf_map)
        with_dist = sum(1 for exs in tf_map.values() for e in exs if e.price_distance is not None)
        total = sum(len(v) for v in tf_map.values())
        print(f"  {asset}: {with_dist}/{total} extrema have price_distance")

    # ------------------------------------------------------------------
    # Stage 3+4: cross-asset L2/L3
    # ------------------------------------------------------------------
    print("\n--- Stage 3+4: L2/L3 Cross-Asset Confluence ---")
    # Flatten to one list per asset for cross-asset matching.
    all_by_asset: dict[str, list[RichExtremum]] = {
        asset: [e for exs in tf_map.values() for e in exs]
        for asset, tf_map in all_tf_maps.items()
    }
    # Use 1h tf_minutes as the cross-asset match window fallback.
    flat_tf_minutes = {tf: m for ad in asset_data.values() for tf, m in ad.tf_minutes.items()}

    stage3_l2(all_by_asset, flat_tf_minutes)
    stage4_l3(all_by_asset, flat_tf_minutes)
    max_l3 = max((e.l3_confluence for exs in all_by_asset.values() for e in exs), default=0)
    print(f"  Max L3 confluence found: {max_l3}")

    # ------------------------------------------------------------------
    # Collect all extrema
    # ------------------------------------------------------------------
    all_ex: list[RichExtremum] = [e for exs in all_by_asset.values() for e in exs]
    print(f"\nTotal extrema: {len(all_ex)}")

    # ------------------------------------------------------------------
    # Per-asset summaries
    # ------------------------------------------------------------------
    print(f"\n{sep88}")
    print("  PER-ASSET SUMMARY")
    print(sep88)
    for asset in ASSETS:
        if asset in asset_data:
            asset_exs = [e for e in all_ex if e.asset == asset]
            print_asset_summary(asset, asset_exs)

    print_l1_histogram(all_ex)
    print_price_dist_histogram(all_ex)

    # ------------------------------------------------------------------
    # Top by L3
    # ------------------------------------------------------------------
    sorted_l3 = sorted(all_ex, key=lambda e: (e.l3_confluence, e.l2_confluence, e.l1_confluence), reverse=True)
    print_section("TOP 15 BY L3 CONFLUENCE  (cross-asset, cross-TF)", sorted_l3, n=15)

    # ------------------------------------------------------------------
    # Top by L2
    # ------------------------------------------------------------------
    sorted_l2 = sorted(all_ex, key=lambda e: (e.l2_confluence, e.l1_confluence, e.level_of_extremity), reverse=True)
    print_section("TOP 15 BY L2 CONFLUENCE  (cross-asset)", sorted_l2, n=15)

    # ------------------------------------------------------------------
    # Per-asset top by L1
    # ------------------------------------------------------------------
    for asset in ASSETS:
        if asset not in asset_data:
            continue
        asset_exs = [e for e in all_ex if e.asset == asset]
        sorted_l1 = sorted(asset_exs, key=lambda e: (e.l1_confluence, e.level_of_extremity), reverse=True)
        print_section(f"TOP 10 {asset} BY L1 CONFLUENCE", sorted_l1, n=10)

    # ------------------------------------------------------------------
    # Per-asset top by |price distance %|
    # ------------------------------------------------------------------
    for asset in ASSETS:
        if asset not in asset_data:
            continue
        asset_exs = [e for e in all_ex if e.asset == asset and e.price_distance_pct is not None]
        sorted_dist = sorted(asset_exs, key=lambda e: abs(e.price_distance_pct or 0), reverse=True)
        print_section(f"TOP 10 {asset} BY |PRICE DISTANCE %|", sorted_dist, n=10)

    # ------------------------------------------------------------------
    # Sharp clean reversals (R2>0.5 on both sides, w=4)
    # ------------------------------------------------------------------
    sharp: list[RichExtremum] = []
    for ex in all_ex:
        sb = ex.slope_before.get(4, 0.0)
        sa = ex.slope_after.get(4, 0.0)
        r2b = ex.r2_before.get(4, 0.0)
        r2a = ex.r2_after.get(4, 0.0)
        is_sharp = (
            (ex.kind == "max" and sb > 0 and sa < 0) or
            (ex.kind == "min" and sb < 0 and sa > 0)
        )
        if is_sharp and r2b > 0.5 and r2a > 0.5:
            sharp.append(ex)

    if sharp:
        sharp_sorted = sorted(sharp, key=lambda e: abs(e.slope_before.get(4, 0)) + abs(e.slope_after.get(4, 0)), reverse=True)
        print_section("TOP 15 SHARP CLEAN REVERSALS  (R2>0.5, w=4, correct direction)", sharp_sorted, n=15)
    else:
        print("\n  No sharp reversals found with R2>0.5 on w=4.")

    print(f"\n{sep88}")
    print("  Done.")
    print(f"{sep88}\n")


if __name__ == "__main__":
    main()
