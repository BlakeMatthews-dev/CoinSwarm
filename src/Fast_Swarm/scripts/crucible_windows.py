"""
Multi-regime crucible sweep (CLI) - thin wrapper over
AnalysisService.run_regime_windows.

Evaluates every active agent on ALPHA across three bounded regime windows
(blowoff / chopbull / bear), bear protection ON, per-asset alpha persisted to
crucible_sweep_windows. All logic lives in System/Services/analysis_service.py.

    python -m Fast_Swarm.scripts.crucible_windows --label all
    python -m Fast_Swarm.scripts.crucible_windows --label chopbull --limit 2
"""

import argparse
import asyncio

from Fast_Swarm.Database import async_session_maker
from Fast_Swarm.System.Services.analysis_service import REGIME_WINDOWS, AnalysisService


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="all", help="blowoff | chopbull | bear | all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    labels = None if args.label == "all" else [args.label]
    svc = AnalysisService()
    result = await svc.run_regime_windows(
        async_session_maker, labels=labels, limit=args.limit, force=args.force
    )
    for label in (labels or list(REGIME_WINDOWS.keys())):
        print(f"[Win:{label}] {result.get(label)}")


if __name__ == "__main__":
    asyncio.run(main())
