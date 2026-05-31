-- 012_backtest_run_tracking.sql
--
-- Run-tracking tables the hardened BacktestOrchestrator uses to CLAIM
-- pattern/agent backtests (Phase 2 batch-claim, Phase 3 per-agent runs) so
-- concurrent/duplicate work is avoided and per-run metrics are recorded.
-- These are NEW tables (no existing-row migration) and are created by
-- Database.py at startup; this file makes them reproducible on a fresh DB and
-- available to test setups. Idempotent.

CREATE TABLE IF NOT EXISTS pattern_backtest_runs (
    id SERIAL PRIMARY KEY,
    pattern_id VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    timeframe VARCHAR NOT NULL,
    start_ts BIGINT NOT NULL,
    end_ts BIGINT NOT NULL,
    regime VARCHAR,
    source VARCHAR,
    total_trades INT DEFAULT 0,
    winning_trades INT DEFAULT 0,
    win_rate FLOAT,
    total_pnl_pct FLOAT,
    max_drawdown_pct FLOAT,
    sharpe_ratio FLOAT,
    sortino_ratio FLOAT,
    calmar_ratio FLOAT,
    profit_factor FLOAT,
    benchmark_return_pct FLOAT,
    alpha_pct FLOAT,
    expectancy_pct FLOAT,
    fitness_score FLOAT,
    duration_days INT,
    status VARCHAR DEFAULT 'completed',
    run_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (pattern_id, symbol, timeframe, start_ts, end_ts)
);

CREATE TABLE IF NOT EXISTS agent_backtest_runs (
    id SERIAL PRIMARY KEY,
    agent_id VARCHAR NOT NULL,
    symbol VARCHAR NOT NULL,
    timeframe VARCHAR NOT NULL,
    start_ts BIGINT NOT NULL,
    end_ts BIGINT NOT NULL,
    regime VARCHAR,
    source VARCHAR,
    total_trades INT DEFAULT 0,
    winning_trades INT DEFAULT 0,
    win_rate FLOAT,
    total_pnl_pct FLOAT,
    max_drawdown_pct FLOAT,
    sharpe_ratio FLOAT,
    sortino_ratio FLOAT,
    calmar_ratio FLOAT,
    profit_factor FLOAT,
    benchmark_return_pct FLOAT,
    alpha_pct FLOAT,
    expectancy_pct FLOAT,
    fitness_score FLOAT,
    duration_days INT,
    run_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE (agent_id, symbol, timeframe, start_ts, end_ts)
);
