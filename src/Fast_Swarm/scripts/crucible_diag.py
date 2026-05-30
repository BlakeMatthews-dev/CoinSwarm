"""Read-only diagnostic: why did 0 agents graduate?

For a few eligible active agents, replay the crucible OOS gauntlet and print BTC
trade count + per-regime BTC alpha (the graduation signal). No DB writes.
"""

import asyncio
from datetime import datetime, timedelta

from sqlmodel import select

from Fast_Swarm.Agents.Models.agent_models import Agent
from Fast_Swarm.Database import async_session_maker
from Fast_Swarm.System.Services.crucible_test_service import CrucibleTestService


async def run(limit: int) -> None:
    svc = CrucibleTestService()
    async with async_session_maker() as session:
        agents = (
            await session.execute(
                select(Agent).where(Agent.status == "active", Agent.generation >= 3).order_by(Agent.level.desc()).limit(limit)
            )
        ).scalars().all()

        from Fast_Swarm.local_agents.backtest.engine import create_backtest_engine
        from Fast_Swarm.local_agents.core.state import AgentRecord
        from Fast_Swarm.Patterns.Models.pattern_models import Pattern

        oos_cutoff = datetime.utcnow() - timedelta(days=180)
        oos_ms = int(oos_cutoff.timestamp() * 1000)
        now_ms = int(datetime.utcnow().timestamp() * 1000)
        assets = ["BTC", "ETH", "SOL", "BNB", "ADA", "XRP", "DOT", "LINK", "MATIC", "AVAX"]

        for ag in agents:
            from Fast_Swarm.Agents.Services.backtest_service import _extract_pattern_refs

            embedded, ref_ids = _extract_pattern_refs(ag)
            pdefs = {p["pattern_id"]: {"entry_conditions": p.get("entry_conditions"), "exit_conditions": p.get("exit_conditions"), "fitness_score": p.get("fitness_score")} for p in embedded if p.get("pattern_id")}
            if ref_ids:
                for p in (await session.exec(select(Pattern).where(Pattern.pattern_id.in_(ref_ids)))).all():
                    pdefs[p.pattern_id] = {"entry_conditions": p.entry_conditions, "exit_conditions": p.exit_conditions, "fitness_score": p.fitness_score}
                    embedded.append({"pattern_id": p.pattern_id, "entry_conditions": p.entry_conditions, "exit_conditions": p.exit_conditions})
            engine = create_backtest_engine(patterns=pdefs)
            engine.apply_bear_protection = True
            rec = AgentRecord(agent_id=ag.agent_id, agent_name=ag.agent_id, traits=ag.traits,
                              pattern_ids=[p["pattern_id"] for p in embedded if p.get("pattern_id")],
                              pattern_copies=embedded, pattern_weights=ag.pattern_weights or {}, generation=0)
            all_trades = []
            for tf in ["1m", "5m", "15m", "1h", "4h", "1d"]:
                all_trades.extend(engine.run(agent=rec, dataset={"assets": assets, "timeframe": tf, "start_ts": oos_ms}))
            btc = [t for t in all_trades if str(getattr(t, "asset", "")).upper().startswith("BTC")]
            ra = await svc._btc_regime_alphas(session, all_trades, oos_ms, now_ms)
            print(f"[diag] {ag.agent_id[:10]} gen{ag.generation} L{ag.level}: total_trades={len(all_trades)} btc_trades={len(btc)} regime_alphas={ra}")


if __name__ == "__main__":
    asyncio.run(run(4))
