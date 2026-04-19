"""
Channel #2 — Web TA Scraping Discovery.

DR 2026-04-09: scrapes a curated set of TA-content sites (Investopedia,
BabyPips, StockCharts ChartSchool, TradingView) and converts the prose
into pattern records via an LLM extractor. Patterns flow into the same
backtest → fitness → cull pipeline as channels #1, #3, #4.

Same shape as `academic_pattern_discovery.py`:
  - `WebPatternDiscoveryService.run_discovery_cycle(session)` is called
    by the orchestrator inside an asyncio.wait_for(180s) wrapper
  - Returns a `WebDiscoveryResult` dataclass with .to_dict() for logging
  - Persists via the same canonical_pattern_hash + ON CONFLICT DO NOTHING
    insert pattern as the academic channel, with origin='web_scrape'

Run as a CLI for smoke testing:
    python -m Fast_Swarm.utilities.web_pattern_discovery \\
        --source investopedia --max-pages 3 --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from Fast_Swarm.utilities.scrapers import (
    BaseScraper,
    ScrapedArticle,
    default_scrapers,
)
from Fast_Swarm.utilities.scrapers.extractor import expand_variations, prose_to_pattern


# ============================================================================
# Result dataclass
# ============================================================================


@dataclass
class WebDiscoveryResult:
    success: bool = False
    sources_run: list[str] = field(default_factory=list)
    pages_fetched: int = 0
    pages_from_cache: int = 0
    articles_parsed: int = 0
    patterns_extracted: int = 0
    extraction_failures: int = 0
    patterns_inserted: int = 0
    patterns_skipped_dup: int = 0
    duration_seconds: float = 0.0
    error: str | None = None
    sample_names: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "sources_run": self.sources_run,
            "pages_fetched": self.pages_fetched,
            "pages_from_cache": self.pages_from_cache,
            "articles_parsed": self.articles_parsed,
            "patterns_extracted": self.patterns_extracted,
            "extraction_failures": self.extraction_failures,
            "patterns_inserted": self.patterns_inserted,
            "patterns_skipped_dup": self.patterns_skipped_dup,
            "duration_seconds": round(self.duration_seconds, 2),
            "error": self.error,
            "sample_names": self.sample_names[:10],
        }


# ============================================================================
# Service
# ============================================================================


class WebPatternDiscoveryService:
    """Channel #2 — TA web-scraping discovery."""

    MAX_PAGES_PER_CYCLE = 20
    MAX_PAGES_PER_SOURCE = 5

    def __init__(self, scrapers: list[BaseScraper] | None = None):
        self.scrapers: list[BaseScraper] = (
            scrapers if scrapers is not None else default_scrapers()
        )

    async def run_discovery_cycle(
        self,
        session: AsyncSession,
        dry_run: bool = False,
    ) -> WebDiscoveryResult:
        start = time.time()
        result = WebDiscoveryResult()
        try:
            print("[WebDiscovery] === Starting web scraping discovery cycle ===")

            articles: list[ScrapedArticle] = []

            # 1. Per-source: fetch + parse, capped at MAX_PAGES_PER_SOURCE
            #    and overall MAX_PAGES_PER_CYCLE.
            for scraper in self.scrapers:
                if result.pages_fetched >= self.MAX_PAGES_PER_CYCLE:
                    break
                source_count = 0
                try:
                    seeds = await scraper.seed_urls()
                except Exception as e:
                    print(f"[WebDiscovery] {scraper.source_name} seed_urls failed: {e}")
                    continue
                if not seeds:
                    continue
                result.sources_run.append(scraper.source_name)

                source_attempts = 0
                for url in seeds:
                    # Budget by ATTEMPTS, not successes — otherwise an
                    # all-403 source spins through every seed URL.
                    if source_attempts >= self.MAX_PAGES_PER_SOURCE:
                        break
                    if result.pages_fetched >= self.MAX_PAGES_PER_CYCLE:
                        break
                    source_attempts += 1
                    try:
                        html, from_cache, status = await scraper.get_or_fetch(
                            session, url
                        )
                    except Exception as e:
                        print(f"[WebDiscovery] {scraper.source_name} fetch error {url}: {e}")
                        continue
                    if not html:
                        continue
                    result.pages_fetched += 1
                    if from_cache:
                        result.pages_from_cache += 1
                    source_count += 1

                    article = scraper.parse(html, url)
                    if article is None:
                        continue
                    if not article.prose:
                        continue
                    result.articles_parsed += 1
                    articles.append(article)

            print(
                f"[WebDiscovery] Fetched {result.pages_fetched} pages "
                f"({result.pages_from_cache} from cache); "
                f"parsed {result.articles_parsed} articles"
            )

            # 2. Extract one base pattern per article (LLM + regex fallback),
            #    then explode into the threshold-sweep + between/not_between
            #    variation set so a single article can produce ~13 patterns
            #    per numeric condition.
            patterns: list[dict[str, Any]] = []
            for article in articles:
                try:
                    base = await prose_to_pattern(article)
                except Exception as e:
                    print(f"[WebDiscovery] extract error {article.url}: {e}")
                    base = None
                if base is None:
                    result.extraction_failures += 1
                    continue
                variants = expand_variations(base)
                patterns.extend(variants)
                result.patterns_extracted += len(variants)

            result.sample_names = [p["name"] for p in patterns[:10]]
            print(
                f"[WebDiscovery] Extracted {result.patterns_extracted} patterns; "
                f"{result.extraction_failures} extraction failures"
            )

            # 3. Persist (skip if --dry-run).
            if dry_run:
                print("[WebDiscovery] DRY RUN — skipping DB insert")
                for p in patterns[:10]:
                    print(f"  pattern: {p['name']}")
                    print(f"    entry: {json.dumps(p['entry_conditions'])}")
                    print(f"    exit:  {json.dumps(p['exit_conditions'])}")
            else:
                inserted, skipped = await self._persist_patterns(session, patterns)
                result.patterns_inserted = inserted
                result.patterns_skipped_dup = skipped
                print(
                    f"[WebDiscovery] Inserted {inserted}/{len(patterns)} patterns "
                    f"({skipped} duplicates skipped)"
                )

            result.success = True
        except Exception as e:
            import traceback
            result.error = f"{type(e).__name__}: {e}"
            print(f"[WebDiscovery] FAILED: {result.error}")
            traceback.print_exc()
            try:
                await session.rollback()
            except Exception:
                pass
        finally:
            result.duration_seconds = time.time() - start
            print(
                f"[WebDiscovery] === Cycle complete in "
                f"{result.duration_seconds:.1f}s ==="
            )
        return result

    async def _persist_patterns(
        self,
        session: AsyncSession,
        patterns: list[dict[str, Any]],
    ) -> tuple[int, int]:
        """
        Insert patterns one at a time with canonical entry_hash dedup.
        Same shape as channel #3's `_persist_patterns`, with origin='web_scrape'.
        """
        from Fast_Swarm.utilities.pattern_hash import canonical_pattern_hash

        inserted = 0
        skipped_dup = 0
        for p in patterns:
            try:
                entry_conditions = p["entry_conditions"]
                exit_conditions = p["exit_conditions"]
                symbol = p.get("symbol")
                timeframe = p.get("timeframe")
                entry_hash = canonical_pattern_hash(
                    entry_conditions, exit_conditions, symbol, timeframe
                )

                result = await session.execute(
                    text(
                        """
                        INSERT INTO patterns (
                            pattern_id, name, origin, is_active, status,
                            entry_conditions, exit_conditions,
                            symbol, timeframe,
                            total_runs, exit_strategy,
                            entry_hash,
                            created_at, updated_at
                        ) VALUES (
                            :pid, :name, :origin, TRUE, 'untested',
                            CAST(:entry AS jsonb), CAST(:exit AS jsonb),
                            :symbol, :timeframe,
                            0, 'scaled_out',
                            :entry_hash,
                            NOW(), NOW()
                        )
                        ON CONFLICT (entry_hash) DO NOTHING
                        RETURNING pattern_id
                        """
                    ),
                    {
                        "pid": p["pattern_id"],
                        "name": p["name"],
                        "origin": p["origin"],
                        "entry": json.dumps(entry_conditions),
                        "exit": json.dumps(exit_conditions),
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "entry_hash": entry_hash,
                    },
                )
                await session.commit()
                if result.rowcount and result.rowcount > 0:
                    inserted += 1
                else:
                    skipped_dup += 1
            except Exception as e:
                print(f"[WebDiscovery] Insert failed for {p['name']}: {e}")
                try:
                    await session.rollback()
                except Exception:
                    pass
        return inserted, skipped_dup


# ============================================================================
# CLI smoke-test entry point
# ============================================================================


async def _cli_main():
    parser = argparse.ArgumentParser(
        description="Channel #2 (web TA scraping) discovery — smoke test CLI"
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Restrict to one source (investopedia|babypips|stockcharts|tradingview)",
    )
    parser.add_argument(
        "--max-pages", type=int, default=None,
        help="Override MAX_PAGES_PER_SOURCE",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Skip DB insert; print extracted pattern JSON instead",
    )
    args = parser.parse_args()

    # Build the scraper list.
    if args.source:
        from Fast_Swarm.utilities.scrapers.babypips import BabyPipsScraper
        from Fast_Swarm.utilities.scrapers.investopedia import InvestopediaScraper
        from Fast_Swarm.utilities.scrapers.stockcharts import StockChartsScraper
        from Fast_Swarm.utilities.scrapers.tradingview import TradingViewScraper
        scraper_map = {
            "investopedia": InvestopediaScraper(),
            "babypips": BabyPipsScraper(),
            "stockcharts": StockChartsScraper(),
            "tradingview": TradingViewScraper(),
        }
        if args.source not in scraper_map:
            print(f"Unknown source: {args.source}")
            return
        scrapers = [scraper_map[args.source]]
    else:
        scrapers = default_scrapers()

    service = WebPatternDiscoveryService(scrapers=scrapers)
    if args.max_pages is not None:
        service.MAX_PAGES_PER_SOURCE = args.max_pages
        service.MAX_PAGES_PER_CYCLE = max(args.max_pages, service.MAX_PAGES_PER_CYCLE)

    # Open a session via the live engine.
    from Fast_Swarm.Database import async_session_maker
    session = async_session_maker()
    try:
        result = await service.run_discovery_cycle(session, dry_run=args.dry_run)
    finally:
        await session.close()
    print()
    print("=" * 60)
    print("RESULT:")
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    asyncio.run(_cli_main())
