-- Add entry_hash unique constraint to patterns + backfill + dedupe.
-- DR 2026-04-08: discovery insert was ON CONFLICT (pattern_id) DO NOTHING
-- with pattern_id being a fresh UUID — so no actual dedup happened.
-- Channels #1 and #4 were re-inserting semantically-identical patterns
-- on every run. With cull now active and discovery producing ~50/cycle,
-- the table grows ~70K rows/month of mostly-duplicates without this.
--
-- Canonical key: SHA256(canonical_json(entry_conditions || exit_conditions
-- || coalesce(symbol,'') || coalesce(timeframe,''))).
--
-- Symbol and timeframe are part of the key because the same logic
-- applied to BTC/1h vs ETH/15m is two genuinely different patterns
-- operationally.

-- 1. Add the column nullable so we can backfill without violating NOT NULL.
ALTER TABLE patterns ADD COLUMN IF NOT EXISTS entry_hash text;

-- 2. Backfill: compute hash for every row that doesn't have one yet.
--    Postgres digest() is in pgcrypto — make sure it's available.
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- Canonicalize the JSON by serializing with sorted keys and no whitespace.
-- jsonb already sorts keys at storage time, so jsonb::text is canonical.
-- The TEXT cast plus concatenation gives us a stable input for sha256.
UPDATE patterns
SET entry_hash = encode(
    digest(
        coalesce(entry_conditions::text, '[]')
        || '|' || coalesce(exit_conditions::text, '[]')
        || '|' || coalesce(symbol, '')
        || '|' || coalesce(timeframe, ''),
        'sha256'
    ),
    'hex'
)
WHERE entry_hash IS NULL;

-- 3. Dedupe: collapse rows with the same entry_hash, keeping the OLDEST
--    (lowest id). Merge stats from the duplicates into the survivor:
--    sum total_runs, periods_tested, total_trades; max fitness_score and
--    peak_fitness; OR-together is_active (any active = active).
WITH groups AS (
    SELECT
        entry_hash,
        min(id) AS keeper_id,
        sum(coalesce(total_runs, 0)) AS sum_runs,
        sum(coalesce(periods_tested, 0)) AS sum_periods,
        sum(coalesce(total_trades, 0)) AS sum_trades,
        max(coalesce(fitness_score, 0)) AS max_fitness,
        max(coalesce(peak_fitness, 0)) AS max_peak,
        bool_or(is_active) AS any_active
    FROM patterns
    WHERE entry_hash IS NOT NULL
    GROUP BY entry_hash
    HAVING count(*) > 1
)
UPDATE patterns p
SET total_runs = g.sum_runs,
    periods_tested = g.sum_periods,
    total_trades = g.sum_trades,
    fitness_score = g.max_fitness,
    peak_fitness = g.max_peak,
    is_active = g.any_active,
    updated_at = NOW()
FROM groups g
WHERE p.id = g.keeper_id;

-- Delete the duplicates (everything except the keeper in each group).
WITH groups AS (
    SELECT
        entry_hash,
        min(id) AS keeper_id
    FROM patterns
    WHERE entry_hash IS NOT NULL
    GROUP BY entry_hash
    HAVING count(*) > 1
)
DELETE FROM patterns
USING groups
WHERE patterns.entry_hash = groups.entry_hash
  AND patterns.id != groups.keeper_id;

-- 4. Now safe to enforce NOT NULL and add the unique index.
ALTER TABLE patterns ALTER COLUMN entry_hash SET NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS patterns_entry_hash_uniq ON patterns(entry_hash);
