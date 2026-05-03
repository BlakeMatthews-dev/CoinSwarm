"""
Unit tests for MarketDataService.

All DB calls are mocked — no real database connection required.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from Fast_Swarm.Infrastructure.Services.market_data_service import MarketDataService


def _mock_session(*, first=None, all_val=None):
    session = AsyncMock()
    result = MagicMock()
    result.first.return_value = first
    result.all.return_value = all_val if all_val is not None else []
    session.exec = AsyncMock(return_value=result)
    return session


def _fake_candle(symbol="BTC", timeframe="1h", close=50000.0):
    return SimpleNamespace(symbol=symbol, timeframe=timeframe, close=close, time=datetime.now(UTC))


class TestGetRecentCandles:
    @pytest.mark.asyncio
    async def test_returns_candles(self):
        candles = [_fake_candle(), _fake_candle(close=51000)]
        session = _mock_session(all_val=candles)
        svc = MarketDataService()
        result = await svc.get_recent_candles(session, "BTC", "1h", limit=2)
        assert result == candles

    @pytest.mark.asyncio
    async def test_empty_symbol_returns_empty(self):
        session = _mock_session(all_val=[])
        svc = MarketDataService()
        result = await svc.get_recent_candles(session, "UNKNOWN", "1h")
        assert result == []


class TestGetCandleRange:
    @pytest.mark.asyncio
    async def test_returns_candles_in_range(self):
        start = datetime(2024, 1, 1, tzinfo=UTC)
        end = datetime(2024, 1, 2, tzinfo=UTC)
        candles = [_fake_candle(), _fake_candle()]
        session = _mock_session(all_val=candles)
        svc = MarketDataService()
        result = await svc.get_candle_range(session, "BTC", "1h", start, end)
        assert result == candles

    @pytest.mark.asyncio
    async def test_empty_range_returns_empty(self):
        start = datetime(2020, 1, 1, tzinfo=UTC)
        end = datetime(2020, 1, 1, tzinfo=UTC)
        session = _mock_session(all_val=[])
        svc = MarketDataService()
        result = await svc.get_candle_range(session, "BTC", "1h", start, end)
        assert result == []


class TestGetLatestPrice:
    @pytest.mark.asyncio
    async def test_returns_close_price(self):
        session = _mock_session(first=50000.0)
        svc = MarketDataService()
        price = await svc.get_latest_price(session, "BTC")
        assert price == 50000.0

    @pytest.mark.asyncio
    async def test_returns_none_when_no_data(self):
        session = _mock_session(first=None)
        svc = MarketDataService()
        price = await svc.get_latest_price(session, "UNKNOWN")
        assert price is None


class TestGetAvailableSymbols:
    @pytest.mark.asyncio
    async def test_returns_symbol_list(self):
        session = _mock_session(all_val=["BTC", "ETH", "SOL"])
        svc = MarketDataService()
        symbols = await svc.get_available_symbols(session)
        assert "BTC" in symbols
        assert len(symbols) == 3

    @pytest.mark.asyncio
    async def test_empty_db_returns_empty_list(self):
        session = _mock_session(all_val=[])
        svc = MarketDataService()
        assert await svc.get_available_symbols(session) == []


class TestGetAvailableTimeframes:
    @pytest.mark.asyncio
    async def test_returns_timeframe_list(self):
        session = _mock_session(all_val=["1h", "4h", "1d"])
        svc = MarketDataService()
        tfs = await svc.get_available_timeframes(session, "BTC")
        assert "1h" in tfs

    @pytest.mark.asyncio
    async def test_unknown_symbol_returns_empty(self):
        session = _mock_session(all_val=[])
        svc = MarketDataService()
        assert await svc.get_available_timeframes(session, "UNKNOWN") == []
