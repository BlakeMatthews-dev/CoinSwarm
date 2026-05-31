"""
P1: agent_backtest_runs run-tracking.

The orchestrator's Phase 3 (AgentBacktestService.backtest_agent_on_windows) now
records one agent_backtest_runs row per agent-window so per-agent per-symbol
alpha is queryable (the table was previously orphaned/empty). Two layers:
  - build_agent_run_rows: pure mapping of enriched window metrics -> row dicts
  - the UPSERT SQL against a real DB (requires_db)
"""

import pytest

from Fast_Swarm.Agents.Services.backtest_service import (
    _AGENT_RUN_UPSERT_SQL,
    build_agent_run_rows,
)


def _window(**over):
    base = {
        "regime": "bull",
        "timeframe": "1h",
        "trades": 4,
        "fitness": 60.0,
        "sortino": 1.2,
        "win_rate": 0.5,
        "roi": 12.0,
        "pnl": 12.0,
        "asset": "BTC",
        "start_ts": 1_700_000_000_000,
        "end_ts": 1_700_086_400_000,
        "benchmark": 5.0,
        "alpha": 7.0,
        "sharpe": 0.9,
        "calmar": 2.0,
        "max_drawdown_pct": 8.0,
    }
    base.update(over)
    return base


# ----------------------------------------------------------------- pure helper
def test_build_rows_maps_one_row_per_window():
    rows = build_agent_run_rows("agent-x", [_window(), _window(asset="ETH", alpha=-2.0)])
    assert len(rows) == 2
    assert {r["symbol"] for r in rows} == {"BTC", "ETH"}
    assert rows[0]["agent_id"] == "agent-x"
    assert rows[0]["source"] == "agent_backtest"


def test_alpha_and_benchmark_carried_through():
    rows = build_agent_run_rows("a", [_window(alpha=7.0, benchmark=5.0, roi=12.0)])
    assert rows[0]["alpha_pct"] == 7.0
    assert rows[0]["benchmark_return_pct"] == 5.0
    assert rows[0]["total_pnl_pct"] == 12.0


def test_winning_trades_derived_from_win_rate():
    # 0.5 * 4 = 2.0 -> 2
    assert build_agent_run_rows("a", [_window(win_rate=0.5, trades=4)])[0]["winning_trades"] == 2
    # None win_rate -> None winning_trades (not 0)
    assert build_agent_run_rows("a", [_window(win_rate=None)])[0]["winning_trades"] is None


def test_windows_missing_run_fields_are_skipped():
    # A window without asset/start_ts (e.g. a malformed/legacy entry) is dropped,
    # not emitted as a junk row.
    bad = {"regime": "bull", "timeframe": "1h", "trades": 1, "win_rate": 0.5}
    assert build_agent_run_rows("a", [bad]) == []


def test_empty_window_list_returns_empty():
    assert build_agent_run_rows("a", []) == []


# ---------------------------------------------------------------- DB upsert SQL
@pytest.mark.requires_db
async def test_upsert_writes_and_is_idempotent(db_session):
    from sqlalchemy import text

    agent_id = "test-run-tracking-agent"
    await db_session.execute(text("DELETE FROM agent_backtest_runs WHERE agent_id = :a"), {"a": agent_id})

    rows = build_agent_run_rows(agent_id, [_window(alpha=7.0)])
    await db_session.execute(text(_AGENT_RUN_UPSERT_SQL), rows)
    await db_session.flush()

    got = (
        await db_session.execute(
            text("SELECT symbol, alpha_pct, benchmark_return_pct, total_trades FROM agent_backtest_runs WHERE agent_id = :a"),
            {"a": agent_id},
        )
    ).all()
    assert len(got) == 1
    assert got[0][0] == "BTC"
    assert float(got[0][1]) == 7.0

    # Re-running the same window UPDATES in place (unique key), no duplicate row.
    rows2 = build_agent_run_rows(agent_id, [_window(alpha=9.0)])
    await db_session.execute(text(_AGENT_RUN_UPSERT_SQL), rows2)
    await db_session.flush()
    got2 = (
        await db_session.execute(
            text("SELECT alpha_pct FROM agent_backtest_runs WHERE agent_id = :a"), {"a": agent_id}
        )
    ).all()
    assert len(got2) == 1
    assert float(got2[0][0]) == 9.0

    await db_session.execute(text("DELETE FROM agent_backtest_runs WHERE agent_id = :a"), {"a": agent_id})
