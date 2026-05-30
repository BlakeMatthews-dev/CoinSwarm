"""
Regression test for the run-tracking linkage on BacktestTrade.

The hardened BacktestOrchestrator + trade_service.persist_backtest_trades write
run_id / run_type, but the disk model had dropped those columns during the
container/disk reconciliation -- so every orchestrator-phase persist threw
"'BacktestTrade' object has no attribute 'run_id'" and silently dropped all
pattern-backtest trade records. These tests pin the columns back on.
"""

from Fast_Swarm.Trades.Models.trade_models import BacktestTrade


def test_backtest_trade_accepts_run_linkage():
    t = BacktestTrade(
        symbol="BTC-USDT",
        side="long",
        entry_timestamp=1_700_000_000_000,
        entry_price=50000,
        run_id=42,
        run_type="pattern_backtest",
    )
    assert t.run_id == 42
    assert t.run_type == "pattern_backtest"


def test_run_linkage_defaults_to_none():
    # Omitting them must not raise and must default to None (not all callers
    # claim a run row -- e.g. chaos discovery).
    t = BacktestTrade(
        symbol="BTC-USDT",
        side="long",
        entry_timestamp=1_700_000_000_000,
        entry_price=50000,
    )
    assert t.run_id is None
    assert t.run_type is None


def test_run_columns_present_on_table():
    cols = BacktestTrade.__table__.columns.keys()
    assert "run_id" in cols
    assert "run_type" in cols
