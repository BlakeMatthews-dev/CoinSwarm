-- 017_paper_trading_peak_balance.sql
--
-- Adds peak_balance to paper_trading_sessions.
-- The AgentPaperTradingService._check_circuit_breaker tracks the highest
-- balance seen and uses it to calculate drawdown from peak.  peak_balance
-- must survive container restarts; without this column the value was lost
-- and the circuit breaker would reset its high-water mark on every boot,
-- making the 25% drawdown kill-switch silently unreliable.

ALTER TABLE paper_trading_sessions
    ADD COLUMN IF NOT EXISTS peak_balance double precision;

-- Backfill: set peak_balance = current_balance for existing sessions so
-- the circuit breaker starts from a sensible high-water mark rather than NULL.
UPDATE paper_trading_sessions
   SET peak_balance = current_balance
 WHERE peak_balance IS NULL;
