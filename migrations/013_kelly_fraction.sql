-- 013: Add kelly_fraction column to agents table
-- Stores the Kelly criterion fraction computed during backtest fitness calculation
-- Used by paper/live trading for position sizing

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'agents' AND column_name = 'kelly_fraction'
    ) THEN
        ALTER TABLE agents ADD COLUMN kelly_fraction FLOAT DEFAULT NULL;
    END IF;
END $$;

-- Verify
SELECT 'Kelly fraction column added' as step,
       COUNT(*) as agents_with_kelly
FROM agents WHERE kelly_fraction IS NOT NULL;
