"""BabyPips School of Pipsology scraper for Channel #2."""

from __future__ import annotations

from datetime import datetime, timezone

from bs4 import BeautifulSoup

from Fast_Swarm.utilities.scrapers.base import BaseScraper, ScrapedArticle


BABYPIPS_SEEDS = [
    "https://www.babypips.com/learn/forex/relative-strength-index",
    "https://www.babypips.com/learn/forex/macd",
    "https://www.babypips.com/learn/forex/bollinger-bands",
    "https://www.babypips.com/learn/forex/stochastic",
    "https://www.babypips.com/learn/forex/adx",
    "https://www.babypips.com/learn/forex/parabolic-sar",
    "https://www.babypips.com/learn/forex/ichimoku-kinko-hyo",
    "https://www.babypips.com/learn/forex/moving-averages",
    "https://www.babypips.com/learn/forex/types-of-moving-averages",
    "https://www.babypips.com/learn/forex/how-to-use-moving-averages",
    "https://www.babypips.com/learn/forex/leading-and-lagging-indicators",
    "https://www.babypips.com/learn/forex/which-indicators-to-use",
    "https://www.babypips.com/learn/forex/japanese-candle-sticks-anatomy",
    "https://www.babypips.com/learn/forex/single-candlestick-patterns",
    "https://www.babypips.com/learn/forex/dual-candlestick-patterns",
]


class BabyPipsScraper(BaseScraper):
    source_name = "babypips"
    base_url = "https://www.babypips.com"
    rate_limit_sec = 1.5
    use_remote_browser = True

    async def seed_urls(self) -> list[str]:
        return list(BABYPIPS_SEEDS)

    def parse(self, html: str, url: str) -> ScrapedArticle | None:
        if not html:
            return None
        soup = BeautifulSoup(html, "html.parser")

        title_el = soup.find("h1")
        title = title_el.get_text(" ", strip=True) if title_el else url

        body_el = (
            soup.select_one("article .lesson-content")
            or soup.find("article")
            or soup.find("main")
        )
        if not body_el:
            return None

        for sel in ["script", "style", ".quiz", ".next-lesson-cta", ".cta", "nav", "aside"]:
            for tag in body_el.select(sel):
                tag.decompose()

        prose = " ".join(body_el.get_text(" ", strip=True).split())[:8000]

        article = ScrapedArticle(
            url=url,
            source=self.source_name,
            title=title,
            prose=prose,
            fetched_at=datetime.now(timezone.utc),
        )
        article.indicators_mentioned = self.detect_indicators(prose)
        return article
