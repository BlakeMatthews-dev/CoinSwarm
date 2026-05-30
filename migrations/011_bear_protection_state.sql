-- 011_bear_protection_state.sql
--
-- Bear-protection regime persistence for the BearStateService / hysteresis
-- pipeline (DR: stateless-stirring-goose). Two tables:
--
--   regime_observations   - one row per RegimeDetectionService.detect() call
--                           (hourly live, plus per-step during backtest replay).
--   bear_protection_state - single-row (scope='global') sticky regime, the
--                           cheap point-of-truth read by the trading loops and
--                           the backtest engine each tick.
--
-- Both use IF NOT EXISTS so this is safe to apply against an existing DB where
-- the tables were created implicitly by SQLModel, and reproducible on a fresh DB.

CREATE TABLE IF NOT EXISTS regime_observations (
    id              BIGSERIAL PRIMARY KEY,
    observed_at     TIMESTAMPTZ NOT NULL,
    btc_price       NUMERIC(18, 2),
    sol_price       NUMERIC(18, 2),
    eth_price       NUMERIC(18, 2),
    bear_protection VARCHAR NOT NULL DEFAULT 'NEUTRAL',  -- DEFENSIVE | NEUTRAL | AGGRESSIVE
    probabilities   JSONB NOT NULL DEFAULT '{}'::jsonb,
    asset_scores    JSONB NOT NULL DEFAULT '{}'::jsonb,
    derivatives     JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_regime_observations_observed_at
    ON regime_observations (observed_at);

CREATE TABLE IF NOT EXISTS bear_protection_state (
    scope        VARCHAR PRIMARY KEY DEFAULT 'global',
    regime       VARCHAR NOT NULL DEFAULT 'NEUTRAL',
    regime_since TIMESTAMPTZ NOT NULL,
    raw_regime   VARCHAR NOT NULL DEFAULT 'NEUTRAL',
    triggered_by VARCHAR,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Seed the single global row so get_current() has a cold-start value.
INSERT INTO bear_protection_state (scope, regime, regime_since, raw_regime, triggered_by, updated_at)
VALUES ('global', 'NEUTRAL', now(), 'NEUTRAL', 'seed', now())
ON CONFLICT (scope) DO NOTHING;
