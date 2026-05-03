-- 016_crucible_scoring.sql
--
-- Updates Crucible to the correct design:
--   - $100k starting balance (was $50k)
--   - overall_fitness stores ROI% (can be negative), not a clamped 0-100 score
--   - current_balance stores the final dollar amount (the "overall leaderboard" score)
--   - regime_scores stores 8 regime ROI% values (1 per specialist/baseline regime)
--
-- All existing entries had assigned_patterns={} so no agent was actually tested.
-- Reset them to 'failed' so they can be retried with correct logic.

-- Reset bogus completed entries (all scored 0 because patterns were empty)
UPDATE crucible_entries
   SET status = 'failed',
       overall_fitness = 0,
       current_balance = 100000.00,
       regime_scores = '{}'::jsonb
 WHERE status = 'completed'
   AND overall_fitness = 0
   AND regime_scores = '{"bear": 0.0, "bull": 0.0, "chop": 0.0, "lowvol": 0.0}'::jsonb;

-- Update default starting balance to 100k
ALTER TABLE crucible_entries
    ALTER COLUMN starting_balance SET DEFAULT 100000.00,
    ALTER COLUMN current_balance  SET DEFAULT 100000.00;
