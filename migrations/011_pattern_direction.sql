-- 011: Add direction column to patterns table
-- Backfills existing patterns with 'long' (safe default)
-- Adds CHECK constraint for valid directions

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM information_schema.columns
        WHERE table_name = 'patterns' AND column_name = 'direction'
    ) THEN
        ALTER TABLE patterns ADD COLUMN direction VARCHAR(10) DEFAULT 'long';
    END IF;
END $$;

UPDATE patterns SET direction = 'long' WHERE direction IS NULL;

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'patterns_direction_check'
    ) THEN
        ALTER TABLE patterns ADD CONSTRAINT patterns_direction_check
            CHECK (direction IN ('long', 'short'));
    END IF;
END $$;

SELECT 'Direction column added' as step,
       COUNT(*) as patterns_with_direction
FROM patterns WHERE direction IS NOT NULL;
