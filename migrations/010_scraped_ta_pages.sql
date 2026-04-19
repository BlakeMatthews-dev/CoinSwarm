-- Channel #2 (Web TA Scraping) HTML cache table.
-- DR 2026-04-09: discovery channel #2 scrapes TA-content sites
-- (Investopedia, BabyPips, StockCharts, TradingView, ...) and converts
-- prose into pattern records via an LLM extractor. To be polite to those
-- sites and avoid re-extracting unchanged content, we cache fetched HTML
-- with a 7-day TTL keyed on URL, plus a content_hash so re-fetches that
-- return identical bytes can skip the LLM extraction step entirely.
--
-- pattern_id is a soft FK to the pattern that was extracted from this
-- page (NULL if extraction failed or hasn't run yet). Provenance only;
-- nothing currently reads it.

CREATE TABLE IF NOT EXISTS scraped_ta_pages (
    id                BIGSERIAL PRIMARY KEY,
    url               TEXT NOT NULL,
    source            TEXT NOT NULL,
    title             TEXT,
    html              TEXT NOT NULL,
    content_hash      TEXT NOT NULL,
    http_status       INTEGER NOT NULL DEFAULT 200,
    fetched_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_extracted_at TIMESTAMPTZ,
    extraction_ok     BOOLEAN,
    pattern_id        TEXT REFERENCES patterns(pattern_id) ON DELETE SET NULL,
    CONSTRAINT scraped_ta_pages_url_unique UNIQUE (url)
);

CREATE INDEX IF NOT EXISTS idx_scraped_ta_pages_source_fetched
    ON scraped_ta_pages (source, fetched_at DESC);

CREATE INDEX IF NOT EXISTS idx_scraped_ta_pages_hash
    ON scraped_ta_pages (content_hash);
