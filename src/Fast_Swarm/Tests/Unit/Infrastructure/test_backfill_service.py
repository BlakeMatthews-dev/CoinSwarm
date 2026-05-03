"""
Unit tests for BackfillService.

Tests the pure helper, close(), _get_exchange(), fetch_ohlcv(), and
store_candles_batch() with mocked ccxt clients and DB sessions.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from Fast_Swarm.Infrastructure.Services.backfill_service import (
    BackfillPriority,
    BackfillService,
    BackfillTask,
    get_exchange_symbol,
)


# ===========================================================================
# Pure helper: get_exchange_symbol
# ===========================================================================


class TestGetExchangeSymbol:
    def test_binance_returns_usdt_pair(self):
        assert get_exchange_symbol("BTC", "binance") == "BTC/USDT"

    def test_coinbase_returns_usd_pair(self):
        assert get_exchange_symbol("ETH", "coinbase") == "ETH/USD"

    def test_unknown_exchange_defaults_to_usdt(self):
        assert get_exchange_symbol("SOL", "kraken") == "SOL/USDT"


# ===========================================================================
# close()
# ===========================================================================


class TestClose:
    @pytest.mark.asyncio
    async def test_close_clears_exchange_clients(self):
        svc = BackfillService()
        fake_client = AsyncMock()
        fake_client.close = AsyncMock()
        svc._exchange_clients["binance"] = fake_client

        await svc.close()

        fake_client.close.assert_awaited_once()
        assert svc._exchange_clients == {}

    @pytest.mark.asyncio
    async def test_close_with_no_clients_is_safe(self):
        svc = BackfillService()
        await svc.close()  # should not raise


# ===========================================================================
# _get_exchange()
# ===========================================================================


class TestGetExchange:
    @pytest.mark.asyncio
    async def test_creates_binance_client(self):
        svc = BackfillService(exchanges=["binance"])
        fake_client = MagicMock()

        with patch("Fast_Swarm.Infrastructure.Services.backfill_service.ccxt") as mock_ccxt:
            mock_ccxt.binanceus.return_value = fake_client
            client = await svc._get_exchange("binance")

        assert client is fake_client
        assert "binance" in svc._exchange_clients

    @pytest.mark.asyncio
    async def test_creates_coinbase_client(self):
        svc = BackfillService()
        fake_client = MagicMock()

        with patch("Fast_Swarm.Infrastructure.Services.backfill_service.ccxt") as mock_ccxt:
            mock_ccxt.coinbase.return_value = fake_client
            client = await svc._get_exchange("coinbase")

        assert client is fake_client

    @pytest.mark.asyncio
    async def test_unknown_exchange_raises(self):
        svc = BackfillService()
        with pytest.raises(ValueError, match="Unknown exchange"):
            await svc._get_exchange("unknown_exchange")

    @pytest.mark.asyncio
    async def test_second_call_reuses_cached_client(self):
        svc = BackfillService()
        fake_client = MagicMock()

        with patch("Fast_Swarm.Infrastructure.Services.backfill_service.ccxt") as mock_ccxt:
            mock_ccxt.binanceus.return_value = fake_client
            first = await svc._get_exchange("binance")
            second = await svc._get_exchange("binance")

        assert first is second
        mock_ccxt.binanceus.assert_called_once()  # not twice


# ===========================================================================
# fetch_ohlcv()
# ===========================================================================


def _make_task(symbol="BTC", timeframe="1h", exchange="binance"):
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    return BackfillTask(
        symbol=symbol,
        timeframe=timeframe,
        exchange=exchange,
        start_ts=now_ms - 3_600_000,  # 1 hour ago
        end_ts=now_ms,
        priority=BackfillPriority.CRITICAL,
    )


class TestFetchOhlcv:
    @pytest.mark.asyncio
    async def test_happy_path_returns_candle_dicts(self):
        task = _make_task()
        now_ms = task.start_ts + 100

        # Fake exchange client — returns one candle then empty to stop loop
        fake_exchange = AsyncMock()
        fake_exchange.fetch_ohlcv = AsyncMock(
            side_effect=[
                [[now_ms, 50000, 50500, 49900, 50200, 1.5]],
                [],  # second call -> loop breaks
            ]
        )

        svc = BackfillService(rate_limit_ms=0)
        svc._exchange_clients["binance"] = fake_exchange

        candles = await svc.fetch_ohlcv(task)

        assert len(candles) == 1
        assert candles[0]["symbol"] == "BTC"
        assert candles[0]["close"] == 50200

    @pytest.mark.asyncio
    async def test_exchange_error_returns_empty_list(self):
        task = _make_task()
        fake_exchange = AsyncMock()
        fake_exchange.fetch_ohlcv = AsyncMock(side_effect=Exception("API timeout"))

        svc = BackfillService(rate_limit_ms=0)
        svc._exchange_clients["binance"] = fake_exchange

        candles = await svc.fetch_ohlcv(task)
        assert candles == []


# ===========================================================================
# store_candles_batch()
# ===========================================================================


class TestStoreCandlesBatch:
    @pytest.mark.asyncio
    async def test_empty_input_returns_zero_immediately(self):
        svc = BackfillService()
        inserted, skipped = await svc.store_candles_batch([])
        assert inserted == 0
        assert skipped == 0

    @pytest.mark.asyncio
    async def test_stores_candles_via_session(self):
        now = datetime.now(UTC)
        candles = [
            {
                "time": now,
                "symbol": "BTC",
                "timeframe": "1h",
                "exchange": "binance",
                "open": 50000.0,
                "high": 50500.0,
                "low": 49900.0,
                "close": 50200.0,
                "volume": 1.5,
            }
        ]

        mock_session = AsyncMock()
        mock_result = MagicMock()
        mock_result.rowcount = 1
        mock_session.execute = AsyncMock(return_value=mock_result)
        mock_session.commit = AsyncMock()

        mock_ctx = AsyncMock()
        mock_ctx.__aenter__ = AsyncMock(return_value=mock_session)
        mock_ctx.__aexit__ = AsyncMock(return_value=False)

        with patch(
            "Fast_Swarm.Infrastructure.Services.backfill_service.async_session_maker",
            return_value=mock_ctx,
        ):
            svc = BackfillService()
            inserted, skipped = await svc.store_candles_batch(candles)

        assert inserted == 1
        assert skipped == 0
