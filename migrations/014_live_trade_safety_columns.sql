-- 014_live_trade_safety_columns.sql
--
-- Adds the four real-money-safety columns to live_trades_unified:
--   client_oid      -- EXEC-1: idempotency key, prevents duplicate fills on retry
--   requested_size  -- EXEC-2: original requested order quantity
--   filled_size     -- EXEC-2: actual quantity filled by the exchange
--   stop_order_id   -- EXEC-8: order id of the resting protective stop
--
-- All columns are nullable to keep historical rows valid. Backfill rule
-- for closed trades: filled_size = size (we treat the existing `size`
-- field as the filled value for legacy data, since partial fills weren't
-- previously tracked). New rows from EXEC-2-aware code path write both
-- requested_size and filled_size explicitly.

ALTER TABLE live_trades_unified
    ADD COLUMN IF NOT EXISTS client_oid       TEXT,
    ADD COLUMN IF NOT EXISTS requested_size   NUMERIC(24, 8),
    ADD COLUMN IF NOT EXISTS filled_size      NUMERIC(24, 8),
    ADD COLUMN IF NOT EXISTS stop_order_id    TEXT;

-- client_oid is queried during reconciliation (restore_live_sessions) to
-- match in-flight orders to pending DB rows after a process restart.
CREATE INDEX IF NOT EXISTS idx_live_trades_unified_client_oid
    ON live_trades_unified (client_oid)
    WHERE client_oid IS NOT NULL;

-- Backfill: closed historical trades should report filled_size = size so
-- audit queries (`filled_size < requested_size` partial-fill flag) don't
-- treat every legacy row as suspicious. Open trades stay NULL — they
-- were written before EXEC-2 and have no truthful filled_size to claim.
UPDATE live_trades_unified
   SET filled_size    = size,
       requested_size = size
 WHERE filled_size IS NULL
   AND status        = 'closed'
   AND size IS NOT NULL;
