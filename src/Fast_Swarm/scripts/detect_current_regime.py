"""
Current Regime Detector.

Pulls recent BTC/ETH/SOL candles from the live candles table,
computes velocity, acceleration, and ADX jerk across 1h/4h/1d
timeframes, runs them through BearProtectionService logic, and
computes a canonical-period similarity score for each asset.

A 4th blended regime is produced with weights: BTC=60%, SOL=30%, ETH=10%.
"""

import os
from datetime import UTC, datetime
from typing import Optional

import psycopg

DB_DSN = (
    f"host={os.getenv('POSTGRES_HOST', 'localhost')} "
    f"port={os.getenv('POSTGRES_PORT', '5440')} "
    f"dbname={os.getenv('POSTGRES_DB', 'coinswarm')} "
    f"user={os.getenv('POSTGRES_USER', 'coinswarm')} "
    f"password={os.getenv('POSTGRES_PASSWORD', 'coinswarm_dev_2024')}"
)

ASSETS = {
    "BTC": ("BTCUSDT", 0.60),
    "SOL": ("SOLUSDT", 0.30),
    "ETH": ("ETHUSDT", 0.10),
}

WINDOW = {
    "1h": 24,
    "4h": 18,
    "1d": 14,
}

REGIMES = ["crash", "blowoff", "recovery", "bull", "bear", "sideways"]

DESCRIPTIONS = {
    "crash":    "rapid drawdown, high panic -- DEFENSIVE posture, reduce exposure",
    "blowoff":  "euphoric melt-up near cycle top -- take profits, watch for reversal",
    "recovery": "bouncing off lows, accumulation phase -- measured entries, build positions",
    "bull":     "steady uptrend, healthy conditions -- full position sizes allowed",
    "bear":     "sustained downtrend -- avoid new longs, hold only high-conviction names",
    "sideways": "range-bound chop -- pattern quality matters most, tight stops",
}


def fetch_closes(conn: psycopg.Connection, asset: str, tf: str, n: int) -> list[float]:
    rows = conn.execute(
        "SELECT close FROM candles "
        "WHERE asset = %s AND timeframe = %s AND is_closed = true "
        "ORDER BY timestamp DESC LIMIT %s",
        (asset, tf, n),
    ).fetchall()
    return [float(r[0]) for r in reversed(rows)]


def fetch_hl(conn: psycopg.Connection, asset: str, tf: str, n: int) -> list[tuple[float, float, float]]:
    rows = conn.execute(
        "SELECT high, low, close FROM candles "
        "WHERE asset = %s AND timeframe = %s AND is_closed = true "
        "ORDER BY timestamp DESC LIMIT %s",
        (asset, tf, n),
    ).fetchall()
    return [(float(h), float(l), float(c)) for h, l, c in reversed(rows)]


def pct_change(prices: list[float], periods: int) -> Optional[float]:
    if len(prices) < periods + 1:
        return None
    ref = prices[-(periods + 1)]
    return (prices[-1] - ref) / ref * 100 if ref != 0 else None


def compute_derivatives(closes: list[float], hl: list[tuple]) -> dict:
    if len(closes) < 5:
        return {"vel": None, "acc": None, "adx_jerk": None}

    vel = pct_change(closes, 4)

    vel_recent = pct_change(closes[-3:], 1)
    vel_prior  = pct_change(closes[-5:-2], 1)
    acc = (vel_recent - vel_prior) if (vel_recent is not None and vel_prior is not None) else None

    if len(hl) >= 3:
        def atr_proxy(row: tuple) -> float:
            h, l, c = row
            return (h - l) / c * 100 if c > 0 else 0.0
        adx_jerk = atr_proxy(hl[-1]) - atr_proxy(hl[-3])
    else:
        adx_jerk = None

    return {"vel": vel, "acc": acc, "adx_jerk": adx_jerk}


def classify_bear_protection(derivs: dict[str, dict]) -> dict:
    EXIT_ACC = -1.5
    EXIT_JERK = -0.5
    ENTRY_VEL = -0.5
    ENTRY_ACC = 1.5

    exit_tfs, entry_tfs = [], []
    for tf, d in derivs.items():
        acc = d.get("acc")
        jerk = d.get("adx_jerk")
        vel = d.get("vel")
        if acc is not None and jerk is not None:
            if acc < EXIT_ACC and jerk < EXIT_JERK:
                exit_tfs.append(tf)
        if vel is not None and acc is not None:
            if vel < ENTRY_VEL and acc > ENTRY_ACC:
                entry_tfs.append(tf)

    if len(exit_tfs) >= 2:
        return {"regime": "DEFENSIVE", "max_pct": 0,   "trigger": f"exit:{','.join(exit_tfs)}"}
    if len(entry_tfs) >= 1:
        return {"regime": "AGGRESSIVE", "max_pct": 90,  "trigger": f"entry:{','.join(entry_tfs)}"}
    return {"regime": "NEUTRAL",    "max_pct": 65,  "trigger": f"exit={len(exit_tfs)} entry={len(entry_tfs)}"}


def infer_simple_regime(closes_1h: list[float]) -> str:
    if len(closes_1h) < 4:
        return "unknown"
    vel = (closes_1h[-1] - closes_1h[-4]) / closes_1h[-4] * 100
    if vel > 1.5:
        return "bull"
    if vel < -1.5:
        return "bear"
    return "chop"


def score_canonical_similarity(derivs_1h: dict, chg_7d: float, chg_30d: float) -> list[tuple[str, float]]:
    vel   = derivs_1h.get("vel")   or 0.0
    acc   = derivs_1h.get("acc")   or 0.0
    jerk  = derivs_1h.get("adx_jerk") or 0.0

    # Fingerprints: (vel_lo, vel_hi, acc_lo, acc_hi, jerk_lo, jerk_hi, 7d_lo, 7d_hi, 30d_lo, 30d_hi)
    FP: dict[str, tuple] = {
        "crash":    (-8.0, -2.0,  -3.0, -1.0,  -0.8, None,  -30.0, None,  -40.0, None),
        "blowoff":  ( 2.0,  8.0,   0.5,  3.0,  None, None,   15.0, None,   50.0, None),
        "recovery": ( 0.5,  3.0,   0.0,  2.0,  None, None,    5.0, 30.0,    0.0, 60.0),
        "bull":     ( 0.5,  3.0,   0.0,  1.5,  None, None,    3.0, 15.0,   10.0, 50.0),
        "bear":     (-3.0, -0.5,  -1.0,  0.5,  -1.0,  0.0,  -20.0, -5.0,  -30.0,-10.0),
        "sideways": (-0.5,  0.5,  -0.5,  0.5,  -0.3,  0.3,   -5.0,  5.0,   -8.0,  8.0),
    }

    WEIGHTS = [2.0, 1.5, 1.0, 2.5, 2.0]  # vel, acc, jerk, 7d, 30d

    def in_range(val: float, lo: Optional[float], hi: Optional[float]) -> float:
        if lo is None and hi is None:
            return 1.0
        if lo is None:
            return 1.0 if val <= hi else max(0.0, 1.0 - abs(val - hi) / max(abs(hi), 1))
        if hi is None:
            return 1.0 if val >= lo else max(0.0, 1.0 - abs(val - lo) / max(abs(lo), 1))
        if lo <= val <= hi:
            return 1.0
        mid = (lo + hi) / 2
        span = max((hi - lo) / 2, 1.0)
        return max(0.0, 1.0 - abs(val - mid) / (span * 2))

    scores = []
    for regime, fp in FP.items():
        v_lo, v_hi, a_lo, a_hi, j_lo, j_hi, d7_lo, d7_hi, d30_lo, d30_hi = fp
        s = (
            in_range(vel,    v_lo,  v_hi)  * WEIGHTS[0] +
            in_range(acc,    a_lo,  a_hi)  * WEIGHTS[1] +
            in_range(jerk,   j_lo,  j_hi)  * WEIGHTS[2] +
            in_range(chg_7d, d7_lo, d7_hi) * WEIGHTS[3] +
            in_range(chg_30d,d30_lo,d30_hi)* WEIGHTS[4]
        )
        scores.append((regime, round(s, 3)))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


def analyze_asset(conn: psycopg.Connection, label: str, db_asset: str) -> dict:
    derivs: dict[str, dict] = {}
    closes_1h: list[float] = []

    for tf, n in WINDOW.items():
        closes = fetch_closes(conn, db_asset, tf, n)
        hl = fetch_hl(conn, db_asset, tf, n)
        if tf == "1h":
            closes_1h = closes
        if len(closes) >= 5:
            derivs[tf] = compute_derivatives(closes, hl)
        else:
            derivs[tf] = {"vel": None, "acc": None, "adx_jerk": None}

    closes_long = fetch_closes(conn, db_asset, "1h", 721)
    chg_7d  = pct_change(closes_1h, min(168, len(closes_1h) - 1)) or 0.0
    chg_30d = pct_change(closes_long, min(720, len(closes_long) - 1)) or 0.0

    price = closes_1h[-1] if closes_1h else 0.0
    bp = classify_bear_protection(derivs)
    simple = infer_simple_regime(closes_1h)
    scores = score_canonical_similarity(derivs.get("1h", {}), chg_7d, chg_30d)

    return {
        "label": label,
        "price": price,
        "chg_7d": chg_7d,
        "chg_30d": chg_30d,
        "derivs": derivs,
        "bear_protection": bp,
        "simple_regime": simple,
        "scores": scores,          # list of (regime, score) sorted desc
        "score_map": dict(scores), # for blending
    }


def blend_scores(results: list[dict], weights: list[float]) -> list[tuple[str, float]]:
    """Weighted blend of canonical similarity scores across assets."""
    blended: dict[str, float] = {r: 0.0 for r in REGIMES}
    for res, w in zip(results, weights):
        for regime, score in res["score_map"].items():
            blended[regime] = blended.get(regime, 0.0) + score * w
    total_w = sum(weights)
    blended = {k: round(v / total_w, 3) for k, v in blended.items()}
    return sorted(blended.items(), key=lambda x: x[1], reverse=True)


def print_asset_block(res: dict) -> None:
    label = res["label"]
    bp = res["bear_protection"]
    scores = res["scores"]
    derivs_1h = res["derivs"].get("1h", {})

    vel  = derivs_1h.get("vel")
    acc  = derivs_1h.get("acc")
    jerk = derivs_1h.get("adx_jerk")

    def fmt(v: Optional[float], suffix: str = "") -> str:
        return f"{v:+.3f}{suffix}" if v is not None else "n/a"

    print(f"  {label}  ${res['price']:>10,.2f}  7d:{res['chg_7d']:+.1f}%  30d:{res['chg_30d']:+.1f}%")
    print(f"    1h: vel={fmt(vel,'%')}  acc={fmt(acc)}  jerk={fmt(jerk)}")
    print(f"    BearProtection: {bp['regime']} (max {bp['max_pct']}%)  trigger={bp['trigger']}")
    print(f"    Velocity regime: {res['simple_regime']}")

    top1, top2 = scores[0], scores[1]
    margin = top1[1] - top2[1]
    conf = "HIGH" if margin > 2.0 else ("MODERATE" if margin > 0.8 else "LOW")
    print(f"    Canonical: {top1[0].upper()} ({top1[1]:.3f}) | 2nd: {top2[0].upper()} ({top2[1]:.3f})  conf={conf}")
    print()


def print_scores_table(label: str, scores: list[tuple[str, float]]) -> None:
    total = sum(s for _, s in scores) or 1.0
    print(f"  {label}")
    for i, (regime, score) in enumerate(scores):
        pct = score / total * 100
        bar = "#" * int(pct / 3)
        tag = " <-- PRIMARY" if i == 0 else (" <-- 2nd" if i == 1 else "")
        print(f"    {regime:<10} {score:6.3f}  {bar:<20}{tag}")
    print()


def main() -> None:
    print("Connecting to database...")
    conn = psycopg.connect(DB_DSN)
    print(f"Time: {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}\n")

    asset_results = []
    asset_weights = []
    for label, (db_asset, weight) in ASSETS.items():
        res = analyze_asset(conn, label, db_asset)
        asset_results.append(res)
        asset_weights.append(weight)

    conn.close()

    blended = blend_scores(asset_results, asset_weights)

    print("=" * 65)
    print("  PER-ASSET REGIME SNAPSHOT")
    print("=" * 65)
    for res in asset_results:
        print_asset_block(res)

    print("=" * 65)
    print("  CANONICAL SIMILARITY DETAIL")
    print("=" * 65)
    for res in asset_results:
        w = dict(zip([r["label"] for r in asset_results], asset_weights))[res["label"]]
        print_scores_table(f"{res['label']}  (weight={int(w*100)}%)", res["scores"])
    print_scores_table(f"BLENDED  (BTC 60% / SOL 30% / ETH 10%)", blended)

    top1, top2 = blended[0], blended[1]
    margin = top1[1] - top2[1]
    conf = "HIGH" if margin > 2.0 else ("MODERATE" if margin > 0.8 else "LOW (mixed)")

    # Blended BearProtection: use BTC as anchor, flag if assets disagree
    bp_votes = [res["bear_protection"]["regime"] for res in asset_results]
    bp_counts = {r: bp_votes.count(r) for r in set(bp_votes)}
    bp_consensus = max(bp_counts, key=bp_counts.get)
    bp_agreement = "unanimous" if len(bp_counts) == 1 else f"split {bp_counts}"

    print("=" * 65)
    print("  BLENDED REGIME VERDICT")
    print("=" * 65)
    print(f"  Primary regime   : {top1[0].upper()}  (score {top1[1]:.3f})")
    print(f"  Second closest   : {top2[0].upper()}  (score {top2[1]:.3f})")
    print(f"  Confidence       : {conf}  (margin {margin:.3f})")
    print(f"  BearProtection   : {bp_consensus}  ({bp_agreement})")
    print()
    print(f"  {top1[0].upper()}: {DESCRIPTIONS[top1[0]]}")
    print(f"  {top2[0].upper()}: {DESCRIPTIONS[top2[0]]}")
    print()
    print("  Hivemind agent selection:")
    if top1[0] in ("crash", "bear"):
        print("    -> Prioritize agents with high crash/bear fitness")
        print("    -> Reduce position sizes, increase stop tightness")
    elif top1[0] in ("blowoff", "bull"):
        print("    -> Prioritize agents with high bull/blowoff fitness")
        print("    -> Full position sizes permitted, trail aggressively")
    elif top1[0] == "recovery":
        print("    -> Prioritize recovery + bull fitness agents")
        print("    -> Measured entries, watch for bear regime flip")
    else:
        print("    -> Prioritize sideways/volatile fitness agents")
        print("    -> Pattern quality over velocity; tight risk management")
    print("=" * 65)


if __name__ == "__main__":
    main()
