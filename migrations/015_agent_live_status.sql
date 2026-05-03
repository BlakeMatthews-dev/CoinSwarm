-- 015_agent_live_status.sql
--
-- PROMO-1: Adds the agent_live_status enum + agents.live_status column.
-- Single source of truth for where an agent sits on the path from
-- backtest -> Crucible -> paper trading.
--
-- State machine:
--   backtest -> in_crucible -> paper_trading
--   paper_trading -> halted -> backtest   (recoverable stop)
--   any -> retired                         (terminal)

CREATE TYPE agent_live_status AS ENUM (
    'backtest',
    'in_crucible',
    'paper_trading',
    'halted',
    'retired'
);

ALTER TABLE agents
    ADD COLUMN IF NOT EXISTS live_status agent_live_status
    NOT NULL DEFAULT 'backtest';

CREATE INDEX IF NOT EXISTS idx_agents_live_status ON agents (live_status);

-- Backfill 1: agents with a row in paper_trading_sessions are already paper trading.
UPDATE agents a
   SET live_status = 'paper_trading'
  FROM paper_trading_sessions s
 WHERE s.agent_id = a.agent_id;

-- Backfill 2: lifecycle-retired/culled/dead agents become retired so the two
-- status axes agree (status=retired and live_status=retired).
UPDATE agents
   SET live_status = 'retired'
 WHERE status IN ('retired', 'culled', 'dead')
   AND live_status = 'backtest';
