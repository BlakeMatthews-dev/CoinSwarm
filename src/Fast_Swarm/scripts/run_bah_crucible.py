"""
Buy-and-Hold Crucible Benchmark.

Runs through the crucible exactly like a real agent:
- Bear protection VETO applies (won't enter in a defensive-regime candle)
- Position sizing is real (100% of capital on first valid candle)
- max_positions=1 so it holds one position and doesn't re-enter while open
- No TP/SL — the engine closes at end_of_data on the last candle
- If bear protection clears and the position was never opened (rare), adds on next valid candle

This gives you a true apples-to-apples BAH baseline vs evolved agents.
"""

import asyncio
import json
import uuid
from datetime import UTC, datetime

from sqlalchemy import text

from Fast_Swarm.Database import async_session_maker


BAH_AGENT_ID = "bah-benchmark-agent-v1"
BAH_SNAPSHOT_ID = f"bah-snapshot-{uuid.uuid4().hex[:8]}"

# Always-true entry: rsi_14 > 0.  Every candle qualifies unless bear protection
# VETOs the entry (same VETO that blocks real agents).
# No real exit conditions — engine uses end_of_data close at last candle price.
BAH_PATTERN = {
    "pattern_id": "bah-always-enter",
    "name": "Buy-and-Hold (benchmark)",
    "direction": "long",
    "entry_conditions": [
        {"indicator": "rsi_14", "operator": ">", "value": 0}
    ],
    "exit_conditions": [
        {"indicator": "rsi_14", "operator": ">", "value": 200}  # never fires
    ],
}

# Realistic trait values — same range as evolved agents.
# 100% position size so it goes all-in on first valid candle.
# SL=99% / TP=9999% so nothing stops it out mid-run (only end_of_data closes).
# max_positions=1 so it holds one position and doesn't pyramid.
BAH_TRAITS = {
    "min_threshold": 0.0,       # no confidence gate
    "max_positions": 1,
    "position_size_pct": 100.0, # deploy all capital
    "take_profit_pct": 9999.0,  # never fires
    "stop_loss_pct": 99.0,      # only fires on -99% move
    "trailing_stop_pct": 0.0,   # no trailing
    "ai_confidence_weight": 0.0,
    "risk_tolerance": 1.0,
}

BAH_ASSIGNED_PATTERNS = {
    "base": [BAH_PATTERN],
    "situational": [],
}


async def ensure_bah_agent(session) -> None:
    from Fast_Swarm.Agents.Models.agent_models import Agent

    existing = await session.execute(
        text("SELECT agent_id FROM agents WHERE agent_id = :aid"),
        {"aid": BAH_AGENT_ID},
    )
    if existing.fetchone():
        print(f"[BAH] Agent row already exists: {BAH_AGENT_ID}")
        return

    now = datetime.now(UTC)
    agent = Agent(
        agent_id=BAH_AGENT_ID,
        name="BuyAndHold_Benchmark",
        level=1,
        generation=1,
        status="active",
        traits=BAH_TRAITS,
        assigned_patterns=BAH_ASSIGNED_PATTERNS,
        pattern_weights={"bah-always-enter": 1.0},
        fitness_score=0,
        created_at=now,
        updated_at=now,
    )
    session.add(agent)
    await session.commit()
    print(f"[BAH] Inserted agent row: {BAH_AGENT_ID}")


async def create_crucible_entry(session) -> int:
    from Fast_Swarm.System.Models.crucible_models import CrucibleEntry

    await session.execute(
        text("DELETE FROM crucible_entries WHERE agent_id = :aid"),
        {"aid": BAH_AGENT_ID},
    )
    await session.commit()

    entry = CrucibleEntry(
        agent_id=BAH_AGENT_ID,
        snapshot_id=BAH_SNAPSHOT_ID,
        level_at_entry=1,
        traits=BAH_TRAITS,
        assigned_patterns=BAH_ASSIGNED_PATTERNS,
        pattern_weights={"bah-always-enter": 1.0},
        status="pending",
        created_at=datetime.now(UTC),
    )
    session.add(entry)
    await session.commit()
    await session.refresh(entry)
    print(f"[BAH] Crucible entry created: id={entry.id}")
    return entry.id


async def main() -> None:
    from Fast_Swarm.System.Services.crucible_test_service import CrucibleTestService

    async with async_session_maker() as session:
        await ensure_bah_agent(session)
        entry_id = await create_crucible_entry(session)

    print(f"[BAH] Running full crucible gauntlet for entry {entry_id}...")
    print("[BAH] (Bear protection VETO active, 100% position sizing, no SL/TP)\n")

    async with async_session_maker() as session:
        service = CrucibleTestService()
        result = await service.run_crucible_test(session, entry_id=entry_id)

    roi = result.get("overall_roi_pct", 0)
    balance = result.get("final_balance", 100_000)
    fitness = result.get("overall_fitness", 0)

    print("\n" + "=" * 65)
    print("  BUY-AND-HOLD CRUCIBLE RESULT")
    print("=" * 65)
    print(f"  Status           : {result.get('status')}")
    print(f"  Starting balance : $100,000")
    print(f"  Final balance    : ${float(balance):>15,.2f}")
    print(f"  Overall ROI      : {float(roi):>10.2f}%")
    print(f"  Overall fitness  : {float(fitness):>10.4f}")
    print()
    print("  --- Evolved agent comparison ---")
    print(f"  Median agent ROI : +2,031%   fitness ~1,900")
    print(f"  Best agent ROI   : +5,687%   fitness ~2,794")
    print()

    regime_scores = result.get("regime_scores", {})
    if regime_scores:
        print("  Per-regime ROI% (BAH vs evolved agents):")
        regime_labels = {
            "crash":    "Crash",
            "blowoff":  "Blow-off top",
            "recovery": "Recovery",
            "bull":     "Bull run",
            "bear":     "Bear market",
            "sideways": "Sideways",
        }
        for k, label in regime_labels.items():
            v = regime_scores.get(k)
            if v is not None:
                print(f"    {label:<16} BAH: {float(v):>8.2f}%")

    print("=" * 65)

    print("\nRaw result (excluding regime_scores):")
    print(json.dumps(
        {k: v for k, v in result.items() if k != "regime_scores"},
        indent=2, default=str
    ))


if __name__ == "__main__":
    asyncio.run(main())
