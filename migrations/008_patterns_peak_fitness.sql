-- Add peak_fitness column to patterns for decay detection.
-- DR 2026-04-08: cull_service.detect_decay was silently disabled because
-- its peak-fitness derivation read fitness_by_regime values as floats but
-- they're actually dicts. The simpler + correct fix is to track peak
-- fitness explicitly: every backtest write checks if the new fitness is a
-- new peak and stores it. detect_decay then compares current vs peak.

ALTER TABLE patterns ADD COLUMN IF NOT EXISTS peak_fitness FLOAT;

-- Backfill: every existing pattern's current fitness IS its peak
-- (we have no historical data to do better — peak grows from here).
UPDATE patterns SET peak_fitness = COALESCE(fitness_score, 0) WHERE peak_fitness IS NULL;

-- For NEW patterns, the default is 0 (not NULL) so the comparison
-- in detect_decay works without a NULL check.
ALTER TABLE patterns ALTER COLUMN peak_fitness SET DEFAULT 0;
