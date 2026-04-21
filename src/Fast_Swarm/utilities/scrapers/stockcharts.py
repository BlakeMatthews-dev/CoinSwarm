"""StockCharts ChartSchool scraper for Channel #2."""

from __future__ import annotations

from datetime import UTC, datetime

from bs4 import BeautifulSoup

from Fast_Swarm.utilities.scrapers.base import BaseScraper, ScrapedArticle

# Discovered live from the StockCharts ChartSchool TOC on 2026-04-09 —
# the previous URL convention was wrong. If these drift again, re-run:
#   docker exec coinswarm-app-1 python -c "import httpx; from bs4 import BeautifulSoup
#   r = httpx.get('https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators',
#       headers={'User-Agent': 'Mozilla/5.0'}, follow_redirects=True)
#   for a in BeautifulSoup(r.text, 'html.parser').find_all('a', href=True):
#       if '/technical-indicators/' in a['href']: print(a['href'])"
_BASE = "https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators"
STOCKCHARTS_SEEDS = [
    f"{_BASE}/relative-strength-index-rsi",
    f"{_BASE}/macd-moving-average-convergence-divergence-oscillator",
    f"{_BASE}/macd-histogram",
    f"{_BASE}/stochastic-oscillator-fast-slow-and-full",
    f"{_BASE}/stochrsi",
    f"{_BASE}/average-directional-index-adx",
    f"{_BASE}/average-true-range-atr-and-average-true-range-percent-atrp",
    f"{_BASE}/aroon",
    f"{_BASE}/aroon-oscillator",
    f"{_BASE}/williams-r",
    f"{_BASE}/commodity-channel-index-cci",
    f"{_BASE}/money-flow-index-mfi",
    f"{_BASE}/on-balance-volume-obv",
    f"{_BASE}/percentage-price-oscillator-ppo",
    f"{_BASE}/rate-of-change-roc",
    f"{_BASE}/trix",
    f"{_BASE}/true-strength-index",
    f"{_BASE}/ultimate-oscillator",
    f"{_BASE}/detrended-price-oscillator-dpo",
    f"{_BASE}/chaikin-money-flow-cmf",
    f"{_BASE}/vortex-indicator",
    f"{_BASE}/connorsrsi",
    f"{_BASE}/coppock-curve",
    f"{_BASE}/balance-of-power-bop",
    f"{_BASE}/bollinger-bandwidth",
]


class StockChartsScraper(BaseScraper):
    source_name = "stockcharts"
    base_url = "https://chartschool.stockcharts.com"
    rate_limit_sec = 1.5

    async def seed_urls(self) -> list[str]:
        return list(STOCKCHARTS_SEEDS)

    def parse(self, html: str, url: str) -> ScrapedArticle | None:
        if not html:
            return None
        soup = BeautifulSoup(html, "html.parser")

        title_el = soup.find("h1")
        title = title_el.get_text(" ", strip=True) if title_el else url

        body_el = soup.select_one("div.article-content") or soup.find("article") or soup.find("main")
        if not body_el:
            return None

        for sel in [
            "script",
            "style",
            "nav",
            "aside",
            "footer",
            ".sidebar",
            "table.example-data",
            ".related-articles",
            ".comments",
        ]:
            for tag in body_el.select(sel):
                tag.decompose()

        prose = " ".join(body_el.get_text(" ", strip=True).split())[:8000]

        article = ScrapedArticle(
            url=url,
            source=self.source_name,
            title=title,
            prose=prose,
            fetched_at=datetime.now(UTC),
        )
        article.indicators_mentioned = self.detect_indicators(prose)
        return article
