-- Migration 011: local extrema fact tables
-- Three tables: local_extrema (parent), local_extrema_pct, local_extrema_slope.
-- Tables are created by SQLModel.metadata.create_all(); this migration adds
-- FK constraints, unique constraint, indexes, and pivot views.

-- --------------------------------------------------------------------------
-- Constraints
-- --------------------------------------------------------------------------

ALTER TABLE local_extrema
    ADD CONSTRAINT IF NOT EXISTS uq_local_extrema_position
    UNIQUE (asset, timeframe, ts, kind);

ALTER TABLE local_extrema_pct
    ADD CONSTRAINT IF NOT EXISTS fk_pct_extremum
    FOREIGN KEY (extremum_id) REFERENCES local_extrema(id) ON DELETE CASCADE;

ALTER TABLE local_extrema_slope
    ADD CONSTRAINT IF NOT EXISTS fk_slope_extremum
    FOREIGN KEY (extremum_id) REFERENCES local_extrema(id) ON DELETE CASCADE;

-- --------------------------------------------------------------------------
-- Indexes
-- --------------------------------------------------------------------------

CREATE INDEX IF NOT EXISTS idx_lex_asset_tf_ts
    ON local_extrema (asset, timeframe, ts DESC);

CREATE INDEX IF NOT EXISTS idx_lex_confluence
    ON local_extrema (asset, kind, confluence DESC);

-- Supports: WHERE src_tf = '1m' AND direction = 'before' AND window = 128 AND above > x
CREATE INDEX IF NOT EXISTS idx_lex_pct_lookup
    ON local_extrema_pct (src_tf, direction, window, above, below);

-- Supports: WHERE direction = 'before' AND window = 128 AND slope < x
CREATE INDEX IF NOT EXISTS idx_lex_slope_lookup
    ON local_extrema_slope (direction, window, slope);

-- --------------------------------------------------------------------------
-- Slope pivot views  (w1 = 2^1 = 2 bars .. w18 = 2^18 = 262144 bars)
-- Join on extremum_id; columns are NULL when a TF does not use that doubling.
-- --------------------------------------------------------------------------

CREATE OR REPLACE VIEW extrema_slope_before AS
SELECT
    extremum_id,
    MAX(slope) FILTER (WHERE window = 2) AS w1,
    MAX(slope) FILTER (WHERE window = 4) AS w2,
    MAX(slope) FILTER (WHERE window = 8) AS w3,
    MAX(slope) FILTER (WHERE window = 16) AS w4,
    MAX(slope) FILTER (WHERE window = 32) AS w5,
    MAX(slope) FILTER (WHERE window = 64) AS w6,
    MAX(slope) FILTER (WHERE window = 128) AS w7,
    MAX(slope) FILTER (WHERE window = 256) AS w8,
    MAX(slope) FILTER (WHERE window = 512) AS w9,
    MAX(slope) FILTER (WHERE window = 1024) AS w10,
    MAX(slope) FILTER (WHERE window = 2048) AS w11,
    MAX(slope) FILTER (WHERE window = 4096) AS w12,
    MAX(slope) FILTER (WHERE window = 8192) AS w13,
    MAX(slope) FILTER (WHERE window = 16384) AS w14,
    MAX(slope) FILTER (WHERE window = 32768) AS w15,
    MAX(slope) FILTER (WHERE window = 65536) AS w16,
    MAX(slope) FILTER (WHERE window = 131072) AS w17,
    MAX(slope) FILTER (WHERE window = 262144) AS w18
FROM local_extrema_slope
WHERE direction = 'before'
GROUP BY extremum_id;

CREATE OR REPLACE VIEW extrema_slope_after AS
SELECT
    extremum_id,
    MAX(slope) FILTER (WHERE window = 2) AS w1,
    MAX(slope) FILTER (WHERE window = 4) AS w2,
    MAX(slope) FILTER (WHERE window = 8) AS w3,
    MAX(slope) FILTER (WHERE window = 16) AS w4,
    MAX(slope) FILTER (WHERE window = 32) AS w5,
    MAX(slope) FILTER (WHERE window = 64) AS w6,
    MAX(slope) FILTER (WHERE window = 128) AS w7,
    MAX(slope) FILTER (WHERE window = 256) AS w8,
    MAX(slope) FILTER (WHERE window = 512) AS w9,
    MAX(slope) FILTER (WHERE window = 1024) AS w10,
    MAX(slope) FILTER (WHERE window = 2048) AS w11,
    MAX(slope) FILTER (WHERE window = 4096) AS w12,
    MAX(slope) FILTER (WHERE window = 8192) AS w13,
    MAX(slope) FILTER (WHERE window = 16384) AS w14,
    MAX(slope) FILTER (WHERE window = 32768) AS w15,
    MAX(slope) FILTER (WHERE window = 65536) AS w16,
    MAX(slope) FILTER (WHERE window = 131072) AS w17,
    MAX(slope) FILTER (WHERE window = 262144) AS w18
FROM local_extrema_slope
WHERE direction = 'after'
GROUP BY extremum_id;
