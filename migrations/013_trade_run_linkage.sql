-- 013_trade_run_linkage.sql
--
-- Links persisted trades back to the run-tracking rows the hardened
-- BacktestOrchestrator creates (migration 012: pattern_backtest_runs /
-- agent_backtest_runs). trade_service.persist_backtest_trades and the
-- orchestrator already write run_id / run_type, but backtest_trades_unified
-- never had the columns -- so every orchestrator-phase persist threw
-- "'BacktestTrade' object has no attribute 'run_id'" and was swallowed,
-- silently dropping all pattern-backtest trade records.
--
-- backtest_trades_unified is created by Database.py create_all from the
-- SQLModel (there is no 001 file); create_all never ALTERs an existing table,
-- so this migration adds the columns to already-provisioned (live) DBs.
-- Idempotent.

ALTER TABLE backtest_trades_unified ADD COLUMN IF NOT EXISTS run_id INTEGER;
ALTER TABLE backtest_trades_unified ADD COLUMN IF NOT EXISTS run_type VARCHAR;

CREATE INDEX IF NOT EXISTS idx_backtest_trades_run ON backtest_trades_unified (run_id);
