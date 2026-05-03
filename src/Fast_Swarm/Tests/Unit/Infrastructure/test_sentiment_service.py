"""
Unit tests for SentimentService.

All DB calls are mocked — no real database connection required.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from Fast_Swarm.Infrastructure.Services.sentiment_service import SentimentService


def _mock_session(*, first=None, all_val=None):
    """Build a mock AsyncSession whose exec() returns canned results."""
    session = AsyncMock()
    result = MagicMock()
    result.first.return_value = first
    result.all.return_value = all_val if all_val is not None else []
    session.exec = AsyncMock(return_value=result)
    return session


def _fake_fg(value=55, classification="Greed"):
    return SimpleNamespace(value=value, classification=classification)


def _fake_dom(dominance=52.3, total_market_cap=1_200_000_000_000):
    return SimpleNamespace(dominance=dominance, total_market_cap=total_market_cap)


def _fake_rate(symbol="BTC-USDT", rate=0.0001):
    return SimpleNamespace(symbol=symbol, rate=rate)


class TestGetFearGreedLatest:
    @pytest.mark.asyncio
    async def test_returns_list_of_readings(self):
        entries = [_fake_fg(55), _fake_fg(60)]
        session = _mock_session(all_val=entries)

        svc = SentimentService()
        result = await svc.get_fear_greed_latest(session, limit=2)

        assert result == entries
        session.exec.assert_called_once()

    @pytest.mark.asyncio
    async def test_empty_db_returns_empty_list(self):
        session = _mock_session(all_val=[])
        svc = SentimentService()
        result = await svc.get_fear_greed_latest(session)
        assert result == []


class TestGetFearGreedCurrent:
    @pytest.mark.asyncio
    async def test_returns_latest_reading(self):
        fg = _fake_fg(42, "Fear")
        session = _mock_session(first=fg)
        svc = SentimentService()
        result = await svc.get_fear_greed_current(session)
        assert result is fg

    @pytest.mark.asyncio
    async def test_returns_none_when_no_data(self):
        session = _mock_session(first=None)
        svc = SentimentService()
        result = await svc.get_fear_greed_current(session)
        assert result is None


class TestGetBtcDominanceLatest:
    @pytest.mark.asyncio
    async def test_returns_list(self):
        entries = [_fake_dom(52.3), _fake_dom(51.8)]
        session = _mock_session(all_val=entries)
        svc = SentimentService()
        result = await svc.get_btc_dominance_latest(session, limit=2)
        assert result == entries

    @pytest.mark.asyncio
    async def test_empty_returns_empty_list(self):
        session = _mock_session(all_val=[])
        svc = SentimentService()
        assert await svc.get_btc_dominance_latest(session) == []


class TestGetBtcDominanceCurrent:
    @pytest.mark.asyncio
    async def test_returns_current(self):
        dom = _fake_dom(53.1)
        session = _mock_session(first=dom)
        svc = SentimentService()
        assert await svc.get_btc_dominance_current(session) is dom

    @pytest.mark.asyncio
    async def test_none_when_empty(self):
        session = _mock_session(first=None)
        svc = SentimentService()
        assert await svc.get_btc_dominance_current(session) is None


class TestGetFundingRates:
    @pytest.mark.asyncio
    async def test_returns_all_rates_unfiltered(self):
        rates = [_fake_rate("BTC-USDT"), _fake_rate("ETH-USDT")]
        session = _mock_session(all_val=rates)
        svc = SentimentService()
        result = await svc.get_funding_rates(session)
        assert result == rates

    @pytest.mark.asyncio
    async def test_symbol_filter_passed_through(self):
        rates = [_fake_rate("BTC-USDT")]
        session = _mock_session(all_val=rates)
        svc = SentimentService()
        result = await svc.get_funding_rates(session, symbol="BTC-USDT")
        assert len(result) == 1
        session.exec.assert_called_once()


class TestGetSentimentSummary:
    @pytest.mark.asyncio
    async def test_summary_with_all_data(self):
        fg = _fake_fg(65, "Greed")
        dom = _fake_dom(52.5, 1_300_000_000_000)

        session = AsyncMock()
        result_mock = MagicMock()
        result_mock.first.side_effect = [fg, dom]
        session.exec = AsyncMock(return_value=result_mock)

        svc = SentimentService()
        summary = await svc.get_sentiment_summary(session)

        assert summary["fear_greed"]["value"] == 65
        assert summary["fear_greed"]["classification"] == "Greed"
        assert summary["btc_dominance"]["dominance"] == 52.5

    @pytest.mark.asyncio
    async def test_summary_with_no_data_returns_nones(self):
        session = AsyncMock()
        result_mock = MagicMock()
        result_mock.first.side_effect = [None, None]
        session.exec = AsyncMock(return_value=result_mock)

        svc = SentimentService()
        summary = await svc.get_sentiment_summary(session)

        assert summary["fear_greed"] is None
        assert summary["btc_dominance"] is None
