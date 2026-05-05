-- Stage 2 schema additions for the local_extrema enrichment pipeline.
-- DR 2026-05-05: adds level_of_extremity, L1/L2/L3 confluence, price_distance,
-- next_extremum_id, and enrich_stage to local_extrema; adds r_squared to
-- local_extrema_slope.
--
-- All changes are additive (nullable or DEFAULT) so they are safe to run
-- against an existing table populated by migration 011.

ALTER TABLE local_extrema
    ADD COLUMN IF NOT EXISTS level_of_extremity  INTEGER,
    ADD COLUMN IF NOT EXISTS largest_tf          TEXT,
    ADD COLUMN IF NOT EXISTS l1_confluence       INTEGER,
    ADD COLUMN IF NOT EXISTS price_distance      DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS price_distance_pct  DOUBLE PRECISION,
    ADD COLUMN IF NOT EXISTS next_extremum_id    BIGINT
        REFERENCES local_extrema(id) ON DELETE SET NULL,
    ADD COLUMN IF NOT EXISTS l2_confluence       INTEGER,
    ADD COLUMN IF NOT EXISTS l3_confluence       INTEGER,
    ADD COLUMN IF NOT EXISTS enrich_stage        INTEGER NOT NULL DEFAULT 0;

ALTER TABLE local_extrema_slope
    ADD COLUMN IF NOT EXISTS r_squared DOUBLE PRECISION;

-- Index for pipeline stage queries (fetch all unfinished rows efficiently).
CREATE INDEX IF NOT EXISTS idx_lex_enrich_stage
    ON local_extrema (enrich_stage, asset);

-- Index for confluence queries (top pivots across all assets).
CREATE INDEX IF NOT EXISTS idx_lex_l1
    ON local_extrema (l1_confluence DESC NULLS LAST)
    WHERE l1_confluence IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_lex_l2
    ON local_extrema (l2_confluence DESC NULLS LAST)
    WHERE l2_confluence IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_lex_l3
    ON local_extrema (l3_confluence DESC NULLS LAST)
    WHERE l3_confluence IS NOT NULL;

-- Index to efficiently find the next opposite extremum for price_distance.
CREATE INDEX IF NOT EXISTS idx_lex_asset_tf_kind_ts
    ON local_extrema (asset, timeframe, kind, ts);
