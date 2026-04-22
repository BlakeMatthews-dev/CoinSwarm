"""Channel #2 source-scraper registry."""

from __future__ import annotations

from Fast_Swarm.utilities.scrapers.babypips import BabyPipsScraper
from Fast_Swarm.utilities.scrapers.base import BaseScraper, ScrapedArticle
from Fast_Swarm.utilities.scrapers.investopedia import InvestopediaScraper
from Fast_Swarm.utilities.scrapers.stockcharts import StockChartsScraper
from Fast_Swarm.utilities.scrapers.tradingview import TradingViewScraper


def default_scrapers() -> list[BaseScraper]:
    """The 4 v1 sources. Edit this list (or pass a custom list to the
    discovery service) to add/remove sources."""
    return [
        InvestopediaScraper(),
        BabyPipsScraper(),
        StockChartsScraper(),
        TradingViewScraper(),
    ]


__all__ = [
    "BaseScraper",
    "ScrapedArticle",
    "InvestopediaScraper",
    "BabyPipsScraper",
    "StockChartsScraper",
    "TradingViewScraper",
    "default_scrapers",
]
