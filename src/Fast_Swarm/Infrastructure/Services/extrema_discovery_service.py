"""
ExtremaDiscoveryService -- staged local-extrema enrichment pipeline.

Stages (stored in LocalExtremum.enrich_stage):
  0 -- raw detection: run_before, run_after, level_of_extremity = run_before (lookahead-safe)
  1 -- L1 confluence: largest_tf, l1_confluence (within one asset, cross-TF)
  2 -- slopes, R2, price_distance to next opposite extremum
  3 -- L2 confluence: sum of l1_confluence across all assets at this pivot
  4 -- L3 confluence: l2_confluence * count(assets with l1_confluence > 1)
  5 -- pct enrichment (same-TF percentile bands, cross-TF sub_tf bands)

Asset processing order: BTC first, ETH second, SOL third, then remaining
assets sorted descending by alignment score (mean L1 confluence against the
BTC/ETH/SOL trio).

This module is intentionally framework-free so it can run in a standalone
script (no DB required) or be called from the FastAPI lifespan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Sequence

from Fast_Swarm.utilities.local_extrema import (
    Extremum,
    PctContext,
    find_local_extrema,
    make_exp_windows,
)

logger = logging.getLogger(__name__)

TF_MINUTES: dict[str, int] = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
    "6h": 360,
    "12h": 720,
    "1d": 1440,
}

# Detection window (bars on each side required to qualify as extremum).
DETECTION_WINDOW = 3

# Trio that anchors asset processing order.
ANCHOR_ASSETS = ("BTC", "ETH", "SOL")


# ---------------------------------------------------------------------------
# Enriched extremum (in-memory representation)
# ---------------------------------------------------------------------------


@dataclass
class RichExtremum:
    """Fully enriched local extremum -- in-memory representation."""

    # Identity
    asset: str
    timeframe: str
    ts: datetime          # bar open time (UTC)
    index: int            # index into the series
    kind: str             # 'min' | 'max'
    value: float

    # Stage 0
    run_before: int = 0
    run_after: int | None = None
    level_of_extremity: int = 0   # run_before only (lookahead-safe; run_after is hindsight)

    # Stage 1 -- L1 confluence
    l1_confluence: int = 0
    largest_tf: str = ""
    contributing_tfs: list[str] = field(default_factory=list)

    # Stage 2 -- slopes + distance
    slope_before: dict[int, float] = field(default_factory=dict)
    slope_after: dict[int, float] = field(default_factory=dict)
    r2_before: dict[int, float] = field(default_factory=dict)
    r2_after: dict[int, float] = field(default_factory=dict)
    price_distance: float | None = None       # next_opposite.value - this.value
    price_distance_pct: float | None = None   # / this.value

    # Stage 3/4 -- cross-asset confluence
    l2_confluence: int = 0
    l3_confluence: int = 0

    # Stage 5 -- pct bands
    pct_before: PctContext = field(default_factory=PctContext)
    pct_after: PctContext = field(default_factory=PctContext)

    enrich_stage: int = 0


# ---------------------------------------------------------------------------
# Per-asset data package
# ---------------------------------------------------------------------------


@dataclass
class AssetData:
    """All timeframe series + timestamps for one asset."""

    asset: str
    # {tf_label: [close, ...]} oldest-first
    closes: dict[str, list[float]]
    # {tf_label: [datetime, ...]} same ordering as closes
    timestamps: dict[str, list[datetime]]
    # minutes per bar for each available TF
    tf_minutes: dict[str, int]


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------


class ExtremaDiscoveryService:
    """
    Discovers and enriches local extrema across multiple assets and timeframes.

    Usage (in-memory / standalone):

        svc = ExtremaDiscoveryService()
        svc.add_asset(AssetData("BTC", closes, timestamps, tf_minutes))
        svc.add_asset(AssetData("ETH", closes, timestamps, tf_minutes))
        svc.run()
        results = svc.all_extrema    # list[RichExtremum] sorted by l3_confluence desc

    The service mutates in-place through the stages so partial results are
    available after each stage.
    """

    def __init__(self, target_days: float = 100.0) -> None:
        self.target_days = target_days
        self._assets: dict[str, AssetData] = {}
        # {asset -> {tf -> [RichExtremum]}}
        self._extrema: dict[str, dict[str, list[RichExtremum]]] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def add_asset(self, data: AssetData) -> None:
        self._assets[data.asset] = data

    @property
    def all_extrema(self) -> list[RichExtremum]:
        out: list[RichExtremum] = []
        for tf_map in self._extrema.values():
            for exs in tf_map.values():
                out.extend(exs)
        return out

    def run(self) -> None:
        """Execute all stages in order."""
        ordered = self._asset_order()
        logger.info("Processing order: %s", ordered)

        # Stage 0: detect per asset/TF
        for asset in ordered:
            self._stage0_detect(asset)

        # Stage 1: L1 confluence per asset
        for asset in ordered:
            self._stage1_l1_confluence(asset)

        # Stage 2: slopes + price distance per asset
        for asset in ordered:
            self._stage2_slopes_and_distance(asset)

        # Stage 3+4: cross-asset L2/L3 confluence
        self._stage3_l2_confluence()
        self._stage4_l3_confluence()

        # Stage 5: same-TF pct bands per asset
        for asset in ordered:
            self._stage5_pct_bands(asset)

    # ------------------------------------------------------------------
    # Asset ordering
    # ------------------------------------------------------------------

    def _asset_order(self) -> list[str]:
        anchors = [a for a in ANCHOR_ASSETS if a in self._assets]
        others = sorted(
            [a for a in self._assets if a not in ANCHOR_ASSETS],
            key=lambda a: -self._alignment_score(a, anchors),
        )
        return anchors + others

    def _alignment_score(self, asset: str, anchors: list[str]) -> float:
        """Placeholder: 0 for all others (no extrema computed yet at ordering time)."""
        return 0.0

    # ------------------------------------------------------------------
    # Stage 0 -- detection
    # ------------------------------------------------------------------

    def _stage0_detect(self, asset: str) -> None:
        data = self._assets[asset]
        tf_map: dict[str, list[RichExtremum]] = {}

        for tf, closes in data.closes.items():
            mins = data.tf_minutes.get(tf)
            if mins is None:
                continue
            windows = make_exp_windows(mins, self.target_days)
            raw = find_local_extrema(
                closes,
                window=DETECTION_WINDOW,
                pct_windows=windows,
                slope_windows=windows,
            )
            ts_list = data.timestamps.get(tf, [])
            rich: list[RichExtremum] = []
            for ex in raw:
                ts = ts_list[ex.index] if ex.index < len(ts_list) else datetime.now(tz=timezone.utc)
                loe = ex.run_before  # lookahead-safe: run_before only; run_after fills in retrospectively
                rich.append(
                    RichExtremum(
                        asset=asset,
                        timeframe=tf,
                        ts=ts,
                        index=ex.index,
                        kind=ex.kind,
                        value=ex.value,
                        run_before=ex.run_before,
                        run_after=ex.run_after,
                        level_of_extremity=loe,
                        slope_before=ex.slope_before,
                        slope_after=ex.slope_after,
                        r2_before=ex.r2_before,
                        r2_after=ex.r2_after,
                        pct_before=ex.pct_before,
                        pct_after=ex.pct_after,
                        enrich_stage=0,
                    )
                )
            tf_map[tf] = rich
            logger.debug("  %s/%s: %d extrema", asset, tf, len(rich))

        self._extrema[asset] = tf_map

    # ------------------------------------------------------------------
    # Stage 1 -- L1 confluence
    # ------------------------------------------------------------------

    def _stage1_l1_confluence(self, asset: str) -> None:
        """
        For each extremum, find the largest TF that also shows a reversal of
        the same kind within its bar duration. L1 = count of all TFs whose
        extremum falls within that anchor window.
        """
        data = self._assets[asset]
        tf_map = self._extrema.get(asset, {})

        # Sort TFs from largest to smallest (in minutes).
        sorted_tfs = sorted(
            [tf for tf in tf_map if data.tf_minutes.get(tf)],
            key=lambda tf: data.tf_minutes[tf],
            reverse=True,
        )

        for tf, exs in tf_map.items():
            tf_mins = data.tf_minutes.get(tf, 1)
            for ex in exs:
                # Search all other TFs for a same-kind extremum near ex.ts.
                # anchor_tf = largest TF with a matching extremum.
                anchor_tf = tf
                anchor_mins = tf_mins
                contributors: list[str] = [tf]

                for other_tf in sorted_tfs:
                    if other_tf == tf:
                        continue
                    other_mins = data.tf_minutes[other_tf]
                    window_mins = max(tf_mins, other_mins)
                    # Look for any extremum of the same kind within window_mins of ex.ts.
                    match = _find_nearest(
                        tf_map.get(other_tf, []),
                        ex.ts,
                        ex.kind,
                        window_seconds=window_mins * 60,
                    )
                    if match is not None:
                        contributors.append(other_tf)
                        if other_mins > anchor_mins:
                            anchor_tf = other_tf
                            anchor_mins = other_mins

                # Now recount only TFs within the anchor window.
                anchor_window_secs = anchor_mins * 60
                final_contributors: list[str] = []
                for other_tf in contributors:
                    if other_tf == tf:
                        final_contributors.append(other_tf)
                        continue
                    other_mins = data.tf_minutes[other_tf]
                    match = _find_nearest(
                        tf_map.get(other_tf, []),
                        ex.ts,
                        ex.kind,
                        window_seconds=anchor_window_secs,
                    )
                    if match is not None:
                        final_contributors.append(other_tf)

                ex.l1_confluence = len(final_contributors)
                ex.largest_tf = anchor_tf
                ex.contributing_tfs = final_contributors
                ex.enrich_stage = 1

    # ------------------------------------------------------------------
    # Stage 2 -- price distance to next opposite extremum
    # ------------------------------------------------------------------

    def _stage2_slopes_and_distance(self, asset: str) -> None:
        """
        Slopes are already populated from detection. Compute price_distance:
        the value difference to the NEXT OPPOSITE extremum on the SAME TF,
        representing theoretical trade profit (long/short PnL target).
        """
        tf_map = self._extrema.get(asset, {})
        for tf, exs in tf_map.items():
            # Sort by timestamp to enable forward scan.
            sorted_exs = sorted(exs, key=lambda e: e.ts)
            for i, ex in enumerate(sorted_exs):
                opposite = "min" if ex.kind == "max" else "max"
                # Find first OPPOSITE extremum after this one on same TF.
                for j in range(i + 1, len(sorted_exs)):
                    candidate = sorted_exs[j]
                    if candidate.kind == opposite:
                        ex.price_distance = candidate.value - ex.value
                        ex.price_distance_pct = (
                            ex.price_distance / ex.value if ex.value != 0.0 else None
                        )
                        break
            for ex in exs:
                ex.enrich_stage = 2

    # ------------------------------------------------------------------
    # Stage 3 -- L2 confluence
    # ------------------------------------------------------------------

    def _stage3_l2_confluence(self) -> None:
        """
        For each extremum, find corresponding extrema of the same kind at
        nearby timestamps on other assets and sum their l1_confluence scores.
        """
        all_by_asset = {
            asset: [ex for tf_exs in tf_map.values() for ex in tf_exs]
            for asset, tf_map in self._extrema.items()
        }

        for asset, tf_map in self._extrema.items():
            for tf, exs in tf_map.items():
                tf_mins = self._assets[asset].tf_minutes.get(tf, 1)
                for ex in exs:
                    l2 = ex.l1_confluence  # include self
                    for other_asset, other_exs in all_by_asset.items():
                        if other_asset == asset:
                            continue
                        match = _find_nearest(
                            other_exs, ex.ts, ex.kind, window_seconds=tf_mins * 60
                        )
                        if match is not None:
                            l2 += match.l1_confluence
                    ex.l2_confluence = l2
                    ex.enrich_stage = 3

    # ------------------------------------------------------------------
    # Stage 4 -- L3 confluence
    # ------------------------------------------------------------------

    def _stage4_l3_confluence(self) -> None:
        """L3 = L2 * count(assets with l1_confluence > 1 at this timestamp)."""
        all_by_asset = {
            asset: [ex for tf_exs in tf_map.values() for ex in tf_exs]
            for asset, tf_map in self._extrema.items()
        }

        for asset, tf_map in self._extrema.items():
            for tf, exs in tf_map.items():
                tf_mins = self._assets[asset].tf_minutes.get(tf, 1)
                for ex in exs:
                    assets_with_strong_l1 = 1 if ex.l1_confluence > 1 else 0
                    for other_asset, other_exs in all_by_asset.items():
                        if other_asset == asset:
                            continue
                        match = _find_nearest(
                            other_exs, ex.ts, ex.kind, window_seconds=tf_mins * 60
                        )
                        if match is not None and match.l1_confluence > 1:
                            assets_with_strong_l1 += 1
                    ex.l3_confluence = ex.l2_confluence * assets_with_strong_l1
                    ex.enrich_stage = 4

    # ------------------------------------------------------------------
    # Stage 5 -- same-TF pct bands
    # ------------------------------------------------------------------

    def _stage5_pct_bands(self, asset: str) -> None:
        """Pct bands are already populated from stage 0 detection; just mark stage."""
        for exs in self._extrema.get(asset, {}).values():
            for ex in exs:
                ex.enrich_stage = 5


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _find_nearest(
    extrema: list[RichExtremum],
    ts: datetime,
    kind: str,
    window_seconds: int,
) -> RichExtremum | None:
    """Return the extremum of `kind` closest to `ts` within `window_seconds`."""
    threshold = timedelta(seconds=window_seconds)
    best: RichExtremum | None = None
    best_delta: timedelta = threshold + timedelta(seconds=1)

    for ex in extrema:
        if ex.kind != kind:
            continue
        delta = abs(ex.ts - ts)
        if delta <= threshold and delta < best_delta:
            best = ex
            best_delta = delta

    return best
