"""Investopedia indicator-page scraper for Channel #2."""

from __future__ import annotations

from datetime import UTC, datetime

from bs4 import BeautifulSoup

from Fast_Swarm.utilities.scrapers.base import BaseScraper, ScrapedArticle

# Curated seed list — well-known indicator definitions on Investopedia.
# v1 has no crawler; if we want more pages later, just append to this list.
INVESTOPEDIA_SEEDS = [
    "https://www.investopedia.com/terms/r/rsi.asp",
    "https://www.investopedia.com/terms/m/macd.asp",
    "https://www.investopedia.com/terms/b/bollingerbands.asp",
    "https://www.investopedia.com/terms/s/stochasticoscillator.asp",
    "https://www.investopedia.com/terms/a/adx.asp",
    "https://www.investopedia.com/terms/a/atr.asp",
    "https://www.investopedia.com/terms/s/supertrend.asp",
    "https://www.investopedia.com/terms/i/ichimoku-cloud.asp",
    "https://www.investopedia.com/terms/c/commoditychannelindex.asp",
    "https://www.investopedia.com/terms/w/williamsr.asp",
    "https://www.investopedia.com/terms/o/onbalancevolume.asp",
    "https://www.investopedia.com/terms/m/mfi.asp",
    "https://www.investopedia.com/terms/t/trix.asp",
    "https://www.investopedia.com/terms/c/chandemomentumoscillator.asp",
    "https://www.investopedia.com/terms/t/tsi.asp",
    "https://www.investopedia.com/terms/r/rateofchange.asp",
    "https://www.investopedia.com/terms/p/parabolicindicator.asp",
    "https://www.investopedia.com/terms/a/aroon.asp",
    "https://www.investopedia.com/terms/d/dmi.asp",
    "https://www.investopedia.com/terms/k/keltnerchannel.asp",
]


class InvestopediaScraper(BaseScraper):
    source_name = "investopedia"
    base_url = "https://www.investopedia.com"
    rate_limit_sec = 1.5
    use_remote_browser = True

    async def seed_urls(self) -> list[str]:
        return list(INVESTOPEDIA_SEEDS)

    def parse(self, html: str, url: str) -> ScrapedArticle | None:
        if not html:
            return None
        soup = BeautifulSoup(html, "html.parser")

        # Title
        title_el = soup.find("h1")
        title = title_el.get_text(" ", strip=True) if title_el else url

        # Body — Investopedia uses both legacy and new templates.
        body_el = (
            soup.find("div", attrs={"data-component": "article-body"}) or soup.find("article") or soup.find("main")
        )
        if not body_el:
            return None

        # Strip noise: ads, related-terms boxes, footnotes, scripts.
        for sel in [
            "script",
            "style",
            "aside",
            "figure",
            ".ad-",
            ".ad",
            ".mntl-recirc",
            ".related-terms",
            ".article-related",
            "sup",
            "noscript",
        ]:
            for tag in body_el.select(sel):
                tag.decompose()

        prose = body_el.get_text(" ", strip=True)
        prose = " ".join(prose.split())  # collapse whitespace
        prose = prose[:8000]

        article = ScrapedArticle(
            url=url,
            source=self.source_name,
            title=title,
            prose=prose,
            fetched_at=datetime.now(UTC),
        )
        article.indicators_mentioned = self.detect_indicators(prose)
        return article
