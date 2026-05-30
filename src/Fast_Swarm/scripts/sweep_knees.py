"""
Kneedle analysis of the crucible_sweep_results ROI distribution.

Finds the "knee" (point of maximum curvature) in the sorted ROI curve across a
range of Kneedle sensitivities (S). The knee separates the catastrophic-loss
tail from the rest of the population, giving a defensible, data-driven cut line
for the hard-delete step instead of a hand-picked number.

Curve setup:
  - x = rank (0..N-1), y = roi_pct sorted ASCENDING (worst agent first).
  - The sorted-ascending ROI curve rises steeply through the catastrophic tail
    then flattens -> concave, increasing.
  - KneeLocator(S=...) with higher S = more conservative (needs a sharper bend
    before it calls a knee); lower S = more eager.

For each sensitivity it reports:
  - knee rank and the ROI value at the knee,
  - how many agents sit at-or-below the knee (i.e. would be deleted if we cut
    everything strictly worse than the knee).

Read-only. Touches nothing but crucible_sweep_results (SELECT).
"""

import argparse
import asyncio

from sqlalchemy import text

from Fast_Swarm.Database import async_session_maker


# Allowlisted numeric columns; metric is interpolated into SQL so it must be
# validated against this set (never user-controlled free text).
_ALLOWED_METRICS = {"roi_pct", "alpha_pct", "bah_pct", "fitness", "n_trades", "win_rate", "max_dd_pct", "sharpe"}


async def load_rois(metric: str):
    if metric not in _ALLOWED_METRICS:
        raise ValueError(f"metric must be one of {sorted(_ALLOWED_METRICS)}")
    async with async_session_maker() as s:
        res = await s.execute(
            text(  # nosec B608 - metric is allowlisted above, not user-controlled
                f"SELECT agent_id, {metric} FROM crucible_sweep_results "
                f"WHERE {metric} IS NOT NULL ORDER BY {metric} ASC"
            )
        )
        return res.fetchall()


def pct(v):
    return f"{v:+.1f}"


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="roi_pct", help="column to analyze (roi_pct | fitness | max_dd_pct)")
    ap.add_argument("--sensitivities", default="0.5,1,2,3,5,10", help="comma list of Kneedle S values")
    args = ap.parse_args()

    from kneed import KneeLocator

    rows = await load_rois(args.metric)
    vals = [float(r[1]) for r in rows]
    n = len(vals)
    if n < 5:
        print(f"[Knees] only {n} rows for {args.metric}; need more before a knee is meaningful")
        return

    x = list(range(n))
    print(
        f"[Knees] metric={args.metric}  N={n}  "
        f"min={pct(vals[0])}  p10={pct(vals[max(0, n // 10)])}  "
        f"median={pct(vals[n // 2])}  max={pct(vals[-1])}"
    )
    print(f"[Knees] catastrophic tail (worst 10): {[round(v, 1) for v in vals[:10]]}")
    print()
    print(f"{'S':>5} | {'knee rank':>9} | {'ROI@knee':>9} | {'#at-or-below':>12} | {'%pop':>5}")
    print("-" * 56)

    for s_str in args.sensitivities.split(","):
        S = float(s_str)
        try:
            kl = KneeLocator(x, vals, S=S, curve="concave", direction="increasing", interp_method="interp1d")
            knee = kl.knee
        except Exception as e:
            print(f"{S:>5} | error: {e}")
            continue
        if knee is None:
            print(f"{S:>5} | {'(none)':>9} | {'':>9} | {'':>12} | {'':>5}")
            continue
        cut = knee + 1
        print(f"{S:>5} | {knee:>9} | {pct(vals[knee]):>9} | {cut:>12} | {100.0 * cut / n:>4.0f}%")


if __name__ == "__main__":
    asyncio.run(main())
