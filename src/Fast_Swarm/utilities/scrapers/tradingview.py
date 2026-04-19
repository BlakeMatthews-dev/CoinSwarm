"""
TradingView ideas scraper for Channel #2.

JS-heavy site → needs Playwright. Playwright is OPTIONAL — if it's not
installed, this scraper logs a warning and reports zero seed_urls so the
discovery service quietly skips it. The other 3 static scrapers run fine
without Playwright.
"""

from __future__ import annotations

from datetime import datetime, timezone

from bs4 import BeautifulSoup

from Fast_Swarm.utilities.scrapers.base import BaseScraper, ScrapedArticle

try:
    from playwright.async_api import async_playwright
    HAS_PLAYWRIGHT = True
except ImportError:
    HAS_PLAYWRIGHT = False


# v1 just hits the editors-picks landing page; the parser pulls the top
# few idea cards out of it. No deep crawling.
TRADINGVIEW_SEED = "https://www.tradingview.com/ideas/editors-picks/"
TRADINGVIEW_MAX_IDEAS = 5


class TradingViewScraper(BaseScraper):
    source_name = "tradingview"
    base_url = "https://www.tradingview.com"
    rate_limit_sec = 3.0  # extra cautious — anti-bot site
    use_remote_browser = True  # JS-heavy + anti-bot → always remote

    async def seed_urls(self) -> list[str]:
        # With remote browser, we don't need local Playwright installed.
        return [TRADINGVIEW_SEED]

    async def fetch(self, url: str) -> tuple[str, int]:
        """
        Override base fetch to use Playwright for JS rendering.
        If use_remote_browser is True, BaseScraper routes to Stronghold.
        Otherwise fall back to local Playwright (if installed).
        """
        if self.use_remote_browser:
            return await self._remote_fetch(url)
        if not HAS_PLAYWRIGHT:
            return "", 0
        await self._rate_limit_sleep(url)
        try:
            async with async_playwright() as pw:
                browser = await pw.chromium.launch(headless=True)
                try:
                    context = await browser.new_context(
                        user_agent=(
                            "Mozilla/5.0 (X11; Linux x86_64) "
                            "AppleWebKit/537.36 CoinSwarmResearchBot/1.0"
                        )
                    )
                    page = await context.new_page()
                    await page.goto(url, wait_until="networkidle", timeout=15000)
                    html = await page.content()
                    return html, 200
                finally:
                    await browser.close()
        except Exception as e:
            print(f"[tradingview] playwright fetch failed: {e}")
            return "", 0

    def parse(self, html: str, url: str) -> ScrapedArticle | None:
        if not html:
            return None
        soup = BeautifulSoup(html, "html.parser")

        # The editors-picks page is a feed of idea cards. Each card has a
        # description block we treat as one mini-article. We collapse the
        # top N cards into one ScrapedArticle (multiple ideas → multiple
        # patterns is too noisy; one aggregate is fine for v1).
        cards = soup.select("div[class*='description']")[:TRADINGVIEW_MAX_IDEAS]
        if not cards:
            return None

        prose_parts = []
        for c in cards:
            txt = c.get_text(" ", strip=True)
            if txt:
                prose_parts.append(txt)
        if not prose_parts:
            return None

        prose = " ".join(prose_parts)[:8000]
        title_el = soup.find("h1")
        title = title_el.get_text(" ", strip=True) if title_el else "TradingView Editors' Picks"

        article = ScrapedArticle(
            url=url,
            source=self.source_name,
            title=title,
            prose=prose,
            fetched_at=datetime.now(timezone.utc),
        )
        article.indicators_mentioned = self.detect_indicators(prose)
        return article
