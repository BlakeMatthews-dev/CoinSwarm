"""
Crucible Sweep (CLI) - thin wrapper over AnalysisService.run_population_sweep.

Runs EVERY active agent through the BEAR-PROTECTED crucible and scores on ALPHA
(vs buy-and-hold), not raw ROI. All logic lives in
System/Services/analysis_service.py; this is just the command-line entry point.

    python -m Fast_Swarm.scripts.crucible_sweep --days 365 --limit 5
"""

import argparse
import asyncio

from Fast_Swarm.Database import async_session_maker
from Fast_Swarm.System.Services.analysis_service import AnalysisService


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    svc = AnalysisService()
    result = await svc.run_population_sweep(
        async_session_maker, days=args.days, limit=args.limit, force=args.force
    )
    print(f"[Sweep] DONE {result}")


if __name__ == "__main__":
    asyncio.run(main())
