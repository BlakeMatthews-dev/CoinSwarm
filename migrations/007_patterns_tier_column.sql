-- Add tier column to patterns table for tier promotion system
-- Tier 1 = Elite, Tier 2 = Proven, Tier 3 = Untested (default), Tier 4 = Weak, Tier 5 = Cull
ALTER TABLE patterns ADD COLUMN IF NOT EXISTS tier integer DEFAULT 3;

-- Set initial tiers based on existing fitness scores
UPDATE patterns SET tier = 1 WHERE fitness_score >= 80 AND tier = 3;
UPDATE patterns SET tier = 2 WHERE fitness_score >= 40 AND fitness_score < 80 AND tier = 3;
