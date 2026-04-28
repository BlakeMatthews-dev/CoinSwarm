"""
Script to start 50 different agents on paper trading.
"""

import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from sqlalchemy import text

from Fast_Swarm.Database import async_session_maker


async def start_50_agents():
    """Find and start 50 different agents on paper trading."""
    async with async_session_maker() as session:
        result = await session.execute(
            text("""
            SELECT agent_id, name, generation, total_trades, total_pnl, win_rate
            FROM agents
            WHERE status = 'active'
              AND total_trades > 0
            ORDER BY sortino_ratio DESC NULLS LAST
            LIMIT 50
            """)
        )

        agents = result.fetchall()

        if not agents:
            print("No active agents with trades found")
            return

        print(f"Found {len(agents)} active agents with trades")
        print("Starting paper trading for 50 agents...")

        from Fast_Swarm.Trading.Services.agent_paper_trading_service import paper_trading_service

        started = 0
        for i, row in enumerate(agents, 1):
            agent_id = row[0]
            agent_name = row[1] if row[1] else f"Agent {i}"

            try:
                res = await paper_trading_service.start_paper_trading(
                    session=session,
                    agent_id=agent_id,
                    symbols=["BTC-USDT"],
                    initial_balance=10000.0,
                )

                if "error" in res:
                    print(f"[{i}/{len(agents)}] ERROR: {res['error']} - {agent_name}")
                else:
                    started += 1
                    print(f"[{i}/{len(agents)}] OK: {agent_name}")

                await asyncio.sleep(0.3)

            except Exception as e:
                print(f"[{i}/{len(agents)}] EXCEPTION: {type(e).__name__}: {str(e)} - {agent_name}")

        print(f"\nDone! Started {started}/{len(agents)} agents on paper trading.")


if __name__ == "__main__":
    asyncio.run(start_50_agents())
