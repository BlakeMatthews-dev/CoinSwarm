"""Regime Detection Service.

Pulls recent BTC/SOL/ETH candles from the live `candles` table, computes
velocity / acceleration / ADX-jerk derivatives across 1h/4h/1d timeframes,
runs them through BearProtection logic, scores canonical-period
similarity per asset, and blends results (BTC 60% / SOL 30% / ETH 10%).

Pure math is copied from `scripts/detect_current_regime.py` so the
service is self-contained — no runtime dependency on the script.

The blended canonical-similarity scores are normalized to sum to 1.0 and
exposed as `probabilities`, the input shape expected by AlphaRankingService.

Persists each observation to `regime_observations` for time-series analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from Fast_Swarm.Trading.Models.live_roster_models import RegimeObservation as RegimeObservationRow


# Asset config: (display_label, db_asset_name, blend_weight)
ASSETS: list[tuple[str, str, float]] = [
    ("BTC", "BTCUSDT", 0.60),
    ("SOL", "SOLUSDT", 0.30),
    ("ETH", "ETHUSDT", 0.10),
]

# enhanced_candles symbol for each candles.asset name (used for historical warmup)
_EC_SYMBOL: dict[str, str] = {
    "BTCUSDT": "BTC",
    "SOLUSDT": "SOL",
    "ETHUSDT": "ETH",
}

# Window size per timeframe (number of candles to fetch for derivative compute)
WINDOWS: dict[str, int] = {"1h": 24, "4h": 18, "1d": 14}

REGIMES: list[str] = ["crash", "blowoff", "recovery", "bull", "bear", "sideways"]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegimeObservation:
    """Detection snapshot at a single point in time."""

    observed_at: datetime
    btc_price: float
    sol_price: float
    eth_price: float
    bear_protection: str  # 'DEFENSIVE' | 'NEUTRAL' | 'AGGRESSIVE'
    probabilities: dict[str, float]  # normalized to sum to 1.0
    asset_scores: dict[str, dict[str, float]]  # per-asset canonical scores
    derivatives: dict[str, dict[str, dict[str, float | None]]]  # vel/acc/jerk per asset×TF


# ---------------------------------------------------------------------------
# Pure math (copied from scripts/detect_current_regime.py)
# ---------------------------------------------------------------------------


def _pct_change(prices: list[float], periods: int) -> float | None:
    if len(prices) < periods + 1:
        return None
    ref = prices[-(periods + 1)]
    return (prices[-1] - ref) / ref * 100 if ref != 0 else None


def _compute_derivatives(closes: list[float], hl: list[tuple[float, float, float]]) -> dict[str, float | None]:
    if len(closes) < 5:
        return {"vel": None, "acc": None, "adx_jerk": None}

    vel = _pct_change(closes, 4)

    vel_recent = _pct_change(closes[-3:], 1)
    vel_prior = _pct_change(closes[-5:-2], 1)
    acc = (vel_recent - vel_prior) if (vel_recent is not None and vel_prior is not None) else None

    adx_jerk: float | None
    if len(hl) >= 3:
        def _atr_proxy(row: tuple[float, float, float]) -> float:
            h, lo, c = row
            return (h - lo) / c * 100 if c > 0 else 0.0
        adx_jerk = _atr_proxy(hl[-1]) - _atr_proxy(hl[-3])
    else:
        adx_jerk = None

    return {"vel": vel, "acc": acc, "adx_jerk": adx_jerk}


def _classify_bear_protection(derivs_by_tf: dict[str, dict[str, float | None]]) -> str:
    """Returns 'DEFENSIVE' | 'NEUTRAL' | 'AGGRESSIVE'."""
    EXIT_ACC = -1.5
    EXIT_JERK = -0.5
    ENTRY_VEL = -0.5
    ENTRY_ACC = 1.5

    exit_tfs: list[str] = []
    entry_tfs: list[str] = []
    for tf, d in derivs_by_tf.items():
        acc = d.get("acc")
        jerk = d.get("adx_jerk")
        vel = d.get("vel")
        if acc is not None and jerk is not None and acc < EXIT_ACC and jerk < EXIT_JERK:
            exit_tfs.append(tf)
        if vel is not None and acc is not None and vel < ENTRY_VEL and acc > ENTRY_ACC:
            entry_tfs.append(tf)

    if len(exit_tfs) >= 2:
        return "DEFENSIVE"
    if len(entry_tfs) >= 2:
        return "AGGRESSIVE"
    return "NEUTRAL"


def _blend_bear_protection(per_asset_bp: dict[str, str]) -> str:
    """Combine per-asset bear-protection signals into one global signal.

    DEFENSIVE: any asset deteriorates (cast wide net — macro catch).
    AGGRESSIVE: BTC specifically shows reversal. BTC leads market recoveries;
    an alt bounce during a BTC crash is not a buy signal for BTC.
    """
    if "DEFENSIVE" in per_asset_bp.values():
        return "DEFENSIVE"
    if per_asset_bp.get("BTC") == "AGGRESSIVE":
        return "AGGRESSIVE"
    return "NEUTRAL"


def _score_canonical_similarity(derivs_1h: dict[str, float | None], chg_7d: float, chg_30d: float) -> dict[str, float]:
    vel = derivs_1h.get("vel") or 0.0
    acc = derivs_1h.get("acc") or 0.0
    jerk = derivs_1h.get("adx_jerk") or 0.0

    # (vel_lo, vel_hi, acc_lo, acc_hi, jerk_lo, jerk_hi, 7d_lo, 7d_hi, 30d_lo, 30d_hi)
    FP: dict[str, tuple[float | None, ...]] = {
        "crash":    (-8.0, -2.0,  -3.0, -1.0,  -0.8, None,  -30.0, None,  -40.0, None),
        "blowoff":  ( 2.0,  8.0,   0.5,  3.0,  None, None,   15.0, None,   50.0, None),
        "recovery": ( 0.5,  3.0,   0.0,  2.0,  None, None,    5.0, 30.0,    0.0, 60.0),
        "bull":     ( 0.5,  3.0,   0.0,  1.5,  None, None,    3.0, 15.0,   10.0, 50.0),
        "bear":     (-3.0, -0.5,  -1.0,  0.5,  -1.0,  0.0,  -20.0, -5.0,  -30.0,-10.0),
        "sideways": (-0.5,  0.5,  -0.5,  0.5,  -0.3,  0.3,   -5.0,  5.0,   -8.0,  8.0),
    }
    weights = [2.0, 1.5, 1.0, 2.5, 2.0]  # vel, acc, jerk, 7d, 30d

    def _in_range(val: float, lo: float | None, hi: float | None) -> float:
        if lo is None and hi is None:
            return 1.0
        if lo is None:
            assert hi is not None
            return 1.0 if val <= hi else max(0.0, 1.0 - abs(val - hi) / max(abs(hi), 1))
        if hi is None:
            return 1.0 if val >= lo else max(0.0, 1.0 - abs(val - lo) / max(abs(lo), 1))
        if lo <= val <= hi:
            return 1.0
        mid = (lo + hi) / 2
        span = max((hi - lo) / 2, 1.0)
        return max(0.0, 1.0 - abs(val - mid) / (span * 2))

    scores: dict[str, float] = {}
    for regime, fp in FP.items():
        v_lo, v_hi, a_lo, a_hi, j_lo, j_hi, d7_lo, d7_hi, d30_lo, d30_hi = fp
        s = (
            _in_range(vel, v_lo, v_hi) * weights[0]
            + _in_range(acc, a_lo, a_hi) * weights[1]
            + _in_range(jerk, j_lo, j_hi) * weights[2]
            + _in_range(chg_7d, d7_lo, d7_hi) * weights[3]
            + _in_range(chg_30d, d30_lo, d30_hi) * weights[4]
        )
        scores[regime] = round(s, 4)
    return scores


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class RegimeDetectionService:
    """Async service that runs detection, persists, and returns observation."""

    async def _fetch_closes(
        self, session: AsyncSession, asset: str, tf: str, n: int,
        as_of_time: datetime | None = None,
    ) -> list[float]:
        if as_of_time is not None:
            # Historical warmup: enhanced_candles has full history back to 2022
            symbol = _EC_SYMBOL.get(asset, asset)
            rows = await session.execute(
                text(
                    "SELECT close FROM enhanced_candles "
                    "WHERE symbol = :symbol AND timeframe = :tf AND exchange = 'binance' "
                    "AND time <= :as_of ORDER BY time DESC LIMIT :n"
                ),
                {"symbol": symbol, "tf": tf, "as_of": as_of_time, "n": n},
            )
        else:
            rows = await session.execute(
                text(
                    "SELECT close FROM candles "
                    "WHERE asset = :asset AND timeframe = :tf AND is_closed = true "
                    "ORDER BY timestamp DESC LIMIT :n"
                ),
                {"asset": asset, "tf": tf, "n": n},
            )
        result = rows.fetchall()
        return [float(r[0]) for r in reversed(result)]

    async def _fetch_hl(
        self, session: AsyncSession, asset: str, tf: str, n: int,
        as_of_time: datetime | None = None,
    ) -> list[tuple[float, float, float]]:
        if as_of_time is not None:
            symbol = _EC_SYMBOL.get(asset, asset)
            rows = await session.execute(
                text(
                    "SELECT high, low, close FROM enhanced_candles "
                    "WHERE symbol = :symbol AND timeframe = :tf AND exchange = 'binance' "
                    "AND time <= :as_of ORDER BY time DESC LIMIT :n"
                ),
                {"symbol": symbol, "tf": tf, "as_of": as_of_time, "n": n},
            )
        else:
            rows = await session.execute(
                text(
                    "SELECT high, low, close FROM candles "
                    "WHERE asset = :asset AND timeframe = :tf AND is_closed = true "
                    "ORDER BY timestamp DESC LIMIT :n"
                ),
                {"asset": asset, "tf": tf, "n": n},
            )
        result = rows.fetchall()
        return [(float(h), float(lo), float(c)) for h, lo, c in reversed(result)]

    async def _analyze_asset(
        self, session: AsyncSession, db_asset: str,
        as_of_time: datetime | None = None,
    ) -> dict[str, Any]:
        derivs: dict[str, dict[str, float | None]] = {}
        closes_1h: list[float] = []
        for tf, n in WINDOWS.items():
            closes = await self._fetch_closes(session, db_asset, tf, n, as_of_time)
            hl = await self._fetch_hl(session, db_asset, tf, n, as_of_time)
            if tf == "1h":
                closes_1h = closes
            derivs[tf] = _compute_derivatives(closes, hl)

        closes_long = await self._fetch_closes(session, db_asset, "1h", 721, as_of_time)
        chg_7d = _pct_change(closes_1h, min(168, max(len(closes_1h) - 1, 1))) or 0.0
        chg_30d = _pct_change(closes_long, min(720, max(len(closes_long) - 1, 1))) or 0.0

        price = closes_1h[-1] if closes_1h else 0.0
        bp_regime = _classify_bear_protection(derivs)
        scores = _score_canonical_similarity(derivs.get("1h", {}), chg_7d, chg_30d)

        return {
            "price": price,
            "chg_7d": chg_7d,
            "chg_30d": chg_30d,
            "derivs": derivs,
            "bear_protection": bp_regime,
            "scores": scores,
        }

    @staticmethod
    def _blend(per_asset: dict[str, dict[str, Any]]) -> dict[str, float]:
        """Weighted blend of per-asset canonical scores."""
        blended: dict[str, float] = dict.fromkeys(REGIMES, 0.0)
        total_w = 0.0
        for label, db_asset, weight in ASSETS:
            scores = per_asset[label]["scores"]
            for regime in REGIMES:
                blended[regime] += scores.get(regime, 0.0) * weight
            total_w += weight
        return {k: round(v / total_w, 4) for k, v in blended.items()}

    @staticmethod
    def _normalize_to_probabilities(blended: dict[str, float]) -> dict[str, float]:
        """Convert raw similarity scores to probabilities that sum to 1.0."""
        total = sum(blended.values())
        if total <= 0:
            return dict.fromkeys(blended, 1.0 / len(blended))
        return {k: round(v / total, 4) for k, v in blended.items()}

    async def detect(
        self, session: AsyncSession,
        as_of_time: datetime | None = None,
    ) -> RegimeObservation:
        """Run detection across BTC/SOL/ETH, blend, persist, return observation.

        Pass as_of_time for historical regime detection (warmup replay).
        Omit for current live detection.
        """
        per_asset: dict[str, dict[str, Any]] = {}
        for label, db_asset, _weight in ASSETS:
            per_asset[label] = await self._analyze_asset(session, db_asset, as_of_time)

        blended_raw = self._blend(per_asset)
        probabilities = self._normalize_to_probabilities(blended_raw)

        per_asset_bp = {label: per_asset[label]["bear_protection"] for label, _, _ in ASSETS}
        bear_protection = _blend_bear_protection(per_asset_bp)

        observed_at = as_of_time if as_of_time is not None else datetime.now(UTC)
        observation = RegimeObservation(
            observed_at=observed_at,
            btc_price=per_asset["BTC"]["price"],
            sol_price=per_asset["SOL"]["price"],
            eth_price=per_asset["ETH"]["price"],
            bear_protection=bear_protection,
            probabilities=probabilities,
            asset_scores={label: per_asset[label]["scores"] for label, _, _ in ASSETS},
            derivatives={label: per_asset[label]["derivs"] for label, _, _ in ASSETS},
        )

        # Persist
        row = RegimeObservationRow(
            observed_at=observed_at,
            btc_price=observation.btc_price,
            sol_price=observation.sol_price,
            eth_price=observation.eth_price,
            bear_protection=observation.bear_protection,
            probabilities=observation.probabilities,
            asset_scores=observation.asset_scores,
            derivatives=observation.derivatives,
        )
        session.add(row)
        await session.commit()

        return observation


# Singleton
_regime_detection: RegimeDetectionService | None = None


def get_regime_detection() -> RegimeDetectionService:
    global _regime_detection
    if _regime_detection is None:
        _regime_detection = RegimeDetectionService()
    return _regime_detection
