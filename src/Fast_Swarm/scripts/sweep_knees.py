"""
Kneedle analysis (CLI) - thin wrapper over AnalysisService.kneedle.

Finds the "knee" (max curvature) in the sorted distribution of a crucible-sweep
metric across a range of Kneedle sensitivities, giving a data-driven cut line
for the hard-delete step. All logic lives in System/Services/analysis_service.py.

    python -m Fast_Swarm.scripts.sweep_knees --metric alpha_pct --sensitivities 0.5,1,2,3,5,10
"""

import argparse
import asyncio

from Fast_Swarm.Database import async_session_maker
from Fast_Swarm.System.Services.analysis_service import AnalysisService


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="roi_pct", help="roi_pct | alpha_pct | fitness | max_dd_pct ...")
    ap.add_argument("--sensitivities", default="0.5,1,2,3,5,10", help="comma list of Kneedle S values")
    args = ap.parse_args()

    sensitivities = [float(s) for s in args.sensitivities.split(",")]
    svc = AnalysisService()
    async with async_session_maker() as session:
        summary = await svc.kneedle(session, metric=args.metric, sensitivities=sensitivities)

    print(
        f"[Knees] metric={args.metric} N={summary['n']} "
        f"min={summary.get('min')} median={summary.get('median')} max={summary.get('max')}"
    )
    if summary.get("note"):
        print(f"[Knees] {summary['note']}")
    print(f"[Knees] worst 10: {summary.get('worst_10')}")
    print(f"{'S':>5} | {'knee rank':>9} | {'val@knee':>9} | {'#<=knee':>8} | {'%pop':>5}")
    print("-" * 50)
    for k in summary.get("knees", []):
        if k.get("knee_rank") is None or "error" in k:
            print(f"{k['S']:>5} | {(k.get('error') or '(none)'):>9}")
        else:
            print(
                f"{k['S']:>5} | {k['knee_rank']:>9} | {k['value_at_knee']:>9} | "
                f"{k['n_at_or_below']:>8} | {k['pct_pop']:>4}%"
            )


if __name__ == "__main__":
    asyncio.run(main())
