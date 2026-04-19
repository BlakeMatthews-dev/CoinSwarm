"""
Base scraper interface for Channel #2 (Web TA Scraping).

DR 2026-04-09: each TA-content site has different HTML structure, so each
gets a per-source subclass. The base class handles the boring shared parts:
HTTP fetch with httpx, robots.txt check, per-domain rate limiting, and a
URL-keyed HTML cache backed by the `scraped_ta_pages` table.

Subclasses provide:
  - `source_name`, `base_url`, `rate_limit_sec` class attrs
  - `seed_urls()` returning a hardcoded list of URLs to fetch this cycle
  - `parse(html, url)` returning a `ScrapedArticle` or None
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

try:
    import httpx
    HAS_HTTPX = True
except ImportError:
    HAS_HTTPX = False

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


# ============================================================================
# Data shape: one parsed TA article
# ============================================================================


@dataclass
class ScrapedArticle:
    """One parsed TA article ready for prose-to-pattern extraction."""
    url: str
    source: str
    title: str
    prose: str                          # cleaned body text, max ~8000 chars
    indicators_mentioned: list[str] = field(default_factory=list)
    fetched_at: datetime | None = None
    content_hash: str = ""

    def __post_init__(self):
        if not self.content_hash:
            self.content_hash = hashlib.sha256(
                (self.url + self.prose).encode("utf-8", "ignore")
            ).hexdigest()


# ============================================================================
# Base scraper
# ============================================================================


CACHE_TTL_SECONDS = 7 * 24 * 3600   # 7-day cache
# Use a real browser UA — bot-style UAs get 403'd by every CDN-fronted
# TA site (Investopedia, StockCharts, ...). Politeness comes from rate
# limiting (1 req/sec/domain) and robots.txt compliance, not from
# advertising as a bot in the header.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
HTTP_TIMEOUT_SECONDS = 15.0


class BaseScraper(ABC):
    """ABC for per-source TA scrapers."""

    source_name: str = "base"
    base_url: str = ""
    rate_limit_sec: float = 1.0

    # Set True on subclasses that need Stronghold's Ranger Elite browser.
    # When True, fetch() routes through StrongholdClient instead of httpx.
    use_remote_browser: bool = False

    # Class-level rate-limit ledger so multiple instances of the same
    # subclass coordinate sleeps. Maps domain → last fetch monotonic time.
    _last_fetch_at: dict[str, float] = {}
    _robots_cache: dict[str, RobotFileParser | None] = {}

    @abstractmethod
    async def seed_urls(self) -> list[str]:
        """Return the hardcoded URL list to fetch this cycle. No crawling."""
        ...

    @abstractmethod
    def parse(self, html: str, url: str) -> ScrapedArticle | None:
        """Parse fetched HTML into a ScrapedArticle, or None if unparseable."""
        ...

    async def check_robots(self, url: str) -> bool:
        """
        Fail-closed robots.txt check. Returns True if the URL is allowed
        for our user-agent. On any robots.txt fetch error, returns False
        (skip the URL rather than risk a violation).
        """
        if not HAS_HTTPX:
            return False
        domain = urlparse(url).netloc
        if domain in self._robots_cache:
            rp = self._robots_cache[domain]
            return bool(rp and rp.can_fetch(USER_AGENT, url))
        try:
            robots_url = f"https://{domain}/robots.txt"
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS) as client:
                r = await client.get(robots_url)
                if r.status_code != 200:
                    # If robots.txt doesn't exist (404), liberal default: allow.
                    if r.status_code == 404:
                        rp = RobotFileParser()
                        rp.parse(["User-agent: *", "Allow: /"])
                        self._robots_cache[domain] = rp
                        return rp.can_fetch(USER_AGENT, url)
                    self._robots_cache[domain] = None
                    return False
                rp = RobotFileParser()
                rp.parse(r.text.splitlines())
                self._robots_cache[domain] = rp
                return rp.can_fetch(USER_AGENT, url)
        except Exception as e:
            print(f"[{self.source_name}] robots.txt fetch failed for {domain}: {e}")
            self._robots_cache[domain] = None
            return False

    async def _rate_limit_sleep(self, url: str) -> None:
        domain = urlparse(url).netloc
        last = self._last_fetch_at.get(domain, 0.0)
        now = time.monotonic()
        wait = self.rate_limit_sec - (now - last)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_fetch_at[domain] = time.monotonic()

    async def fetch(self, url: str) -> tuple[str, int]:
        """Fetch a URL. Routes through Stronghold if use_remote_browser is True."""
        if self.use_remote_browser:
            return await self._remote_fetch(url)
        if not HAS_HTTPX:
            return "", 0
        await self._rate_limit_sleep(url)
        async with httpx.AsyncClient(
            timeout=HTTP_TIMEOUT_SECONDS,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            r = await client.get(url)
            return (r.text or ""), r.status_code

    async def _remote_fetch(self, url: str) -> tuple[str, int]:
        """Fetch via Stronghold's Ranger Elite browser_fetch tool."""
        try:
            from Fast_Swarm.utilities.stronghold_client import StrongholdClient
            sc = StrongholdClient()
            return await sc.fetch(url)
        except Exception as e:
            print(f"[{self.source_name}] remote fetch failed {url}: {e}")
            return "", 0

    async def get_or_fetch(
        self, session: AsyncSession, url: str
    ) -> tuple[str, bool, int]:
        """
        Cache-aware fetch. Returns (html, from_cache, http_status).

        Cache semantics:
          - Look up by URL in scraped_ta_pages
          - If row exists and fetched_at < CACHE_TTL_SECONDS, return cached
          - Otherwise check robots → fetch → upsert row
        """
        # 1. Cache lookup.
        try:
            cache_row = (
                await session.execute(
                    text(
                        """
                        SELECT html, http_status, fetched_at
                        FROM scraped_ta_pages
                        WHERE url = :url
                        """
                    ),
                    {"url": url},
                )
            ).fetchone()
        except Exception as e:
            print(f"[{self.source_name}] cache lookup failed for {url}: {e}")
            cache_row = None
            try:
                await session.rollback()
            except Exception:
                pass

        if cache_row is not None:
            html_cached, status_cached, fetched_at = cache_row
            age = time.time() - fetched_at.timestamp()
            if age < CACHE_TTL_SECONDS:
                return html_cached or "", True, int(status_cached or 0)

        # 2. Robots check before any network call.
        allowed = await self.check_robots(url)
        if not allowed:
            print(f"[{self.source_name}] robots.txt disallowed: {url}")
            return "", False, 0

        # 3. Live fetch.
        try:
            html, status = await self.fetch(url)
        except Exception as e:
            print(f"[{self.source_name}] fetch failed {url}: {e}")
            return "", False, 0

        # Reject non-2xx — anti-bot challenge pages, paywalls, redirects
        # to login. Don't cache them and don't try to parse them.
        if not (200 <= status < 300):
            print(f"[{self.source_name}] non-2xx {status} {url}")
            return "", False, status

        # 4. Upsert cache row.
        if html:
            content_hash = hashlib.sha256(html.encode("utf-8", "ignore")).hexdigest()
            try:
                await session.execute(
                    text(
                        """
                        INSERT INTO scraped_ta_pages
                            (url, source, html, content_hash, http_status, fetched_at)
                        VALUES (:url, :source, :html, :hash, :status, NOW())
                        ON CONFLICT (url) DO UPDATE
                        SET html = EXCLUDED.html,
                            content_hash = EXCLUDED.content_hash,
                            http_status = EXCLUDED.http_status,
                            fetched_at = NOW()
                        """
                    ),
                    {
                        "url": url,
                        "source": self.source_name,
                        "html": html,
                        "hash": content_hash,
                        "status": status,
                    },
                )
                await session.commit()
            except Exception as e:
                print(f"[{self.source_name}] cache upsert failed for {url}: {e}")
                try:
                    await session.rollback()
                except Exception:
                    pass

        return html, False, status

    def detect_indicators(self, prose: str) -> list[str]:
        """
        Cheap regex pre-filter: which canonical indicator names appear in
        the prose? Used as a hint for the LLM extractor and for logging.
        """
        from Fast_Swarm.local_agents.backtest.pattern_matcher import INDICATOR_ALIASES
        canonical = set(INDICATOR_ALIASES.values())
        # Also scan for the human-friendly aliases (RSI, MACD, etc.) — map
        # back to canonical for the result.
        prose_lower = prose.lower()
        hits: set[str] = set()
        for alias, canon in INDICATOR_ALIASES.items():
            if len(alias) < 3:
                continue
            if alias.lower() in prose_lower:
                hits.add(canon)
        return sorted(hits & canonical)
