"""
Unit tests for ExchangeService.

All DB calls are mocked — no real database connection required.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from Fast_Swarm.Infrastructure.Services.exchange_service import ExchangeService


def _mock_session(*, first=None, all_val=None):
    session = AsyncMock()
    result = MagicMock()
    result.first.return_value = first
    result.all.return_value = all_val if all_val is not None else []
    session.exec = AsyncMock(return_value=result)
    return session


def _fake_state(exchange="binance", symbol="BTC-USDT", is_trading=True):
    return SimpleNamespace(exchange=exchange, symbol=symbol, is_trading=is_trading)


class TestGetAllExchanges:
    @pytest.mark.asyncio
    async def test_returns_exchange_names(self):
        session = _mock_session(all_val=["binance", "coinbase"])
        svc = ExchangeService()
        result = await svc.get_all_exchanges(session)
        assert "binance" in result
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_empty_db_returns_empty(self):
        session = _mock_session(all_val=[])
        svc = ExchangeService()
        assert await svc.get_all_exchanges(session) == []


class TestGetExchangeState:
    @pytest.mark.asyncio
    async def test_returns_state_for_symbol(self):
        state = _fake_state("binance", "BTC-USDT")
        session = _mock_session(first=state)
        svc = ExchangeService()
        result = await svc.get_exchange_state(session, "binance", "BTC-USDT")
        assert result is state

    @pytest.mark.asyncio
    async def test_returns_none_when_not_found(self):
        session = _mock_session(first=None)
        svc = ExchangeService()
        result = await svc.get_exchange_state(session, "unknown_exchange", "FAKE-USDT")
        assert result is None


class TestGetActiveMarketStates:
    @pytest.mark.asyncio
    async def test_returns_active_states(self):
        states = [_fake_state("binance", "BTC-USDT"), _fake_state("binance", "ETH-USDT")]
        session = _mock_session(all_val=states)
        svc = ExchangeService()
        result = await svc.get_active_market_states(session)
        assert result == states
        assert all(s.is_trading for s in result)

    @pytest.mark.asyncio
    async def test_no_active_states_returns_empty(self):
        session = _mock_session(all_val=[])
        svc = ExchangeService()
        result = await svc.get_active_market_states(session)
        assert result == []
