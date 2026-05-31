# Windows + psycopg3 fix: must use SelectorEventLoop, not ProactorEventLoop
import sys

if sys.platform == "win32":
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import asyncio
import logging
import os
import signal
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# =============================================================================
# OpenTelemetry Tracing Setup
# =============================================================================
# Set OTEL_ENABLED=1 to enable tracing, OTEL_EXPORTER=jaeger for Jaeger export
OTEL_ENABLED = os.getenv("OTEL_ENABLED", "0") == "1"

if OTEL_ENABLED:
    try:
        from opentelemetry import trace
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter

        # Create tracer provider with service name
        resource = Resource.create({"service.name": "fast-swarm"})
        provider = TracerProvider(resource=resource)

        # Choose exporter based on env var
        if os.getenv("OTEL_EXPORTER") == "jaeger":
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter

                exporter = OTLPSpanExporter(endpoint=os.getenv("OTEL_ENDPOINT", "localhost:4317"))
                print("[OTel] Using OTLP/Jaeger exporter")
            except ImportError:
                exporter = ConsoleSpanExporter()
                print("[OTel] Jaeger exporter not installed, falling back to console")
        else:
            exporter = ConsoleSpanExporter()
            print("[OTel] Using console exporter (set OTEL_EXPORTER=jaeger for Jaeger)")

        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)

        OTEL_TRACER = trace.get_tracer("fast-swarm")
        print("[OTel] Tracing enabled")
    except ImportError as e:
        print(f"[OTel] OpenTelemetry not installed: {e}")
        print(
            "[OTel] Install with: pip install opentelemetry-api opentelemetry-sdk opentelemetry-instrumentation-fastapi"
        )
        OTEL_ENABLED = False
        OTEL_TRACER = None
else:
    OTEL_TRACER = None

from Fast_Swarm.Agents.Hivemind.Routers import governance_router, hivemind_router
from Fast_Swarm.Agents.Routers import actions_router, evolution_router

# Import Domain Routers
from Fast_Swarm.Agents.Routers import agent_router as agents_router
from Fast_Swarm.Agents.Services.evolution_service import reset_evolution_flag
from Fast_Swarm.Database import init_db
from Fast_Swarm.Dependencies import data_collector, robustness_service, stream_manager
from Fast_Swarm.Docker import ensure_database
from Fast_Swarm.Evolution.Routers import evolution_router as evolution_monitor_router
from Fast_Swarm.Infrastructure.Routers import exchange_router as exchanges_router
from Fast_Swarm.Infrastructure.Routers import market_data_router, sentiment_router
from Fast_Swarm.Infrastructure.Services.backfill_service import startup_backfill

# Window pool for backtest - pre-generated at startup, refreshed daily
from Fast_Swarm.local_agents.backtest.windows import initialize as init_window_pool
from Fast_Swarm.local_agents.backtest.windows import refresh_and_extend as refresh_window_pool
from Fast_Swarm.Patterns.Routers import pattern_router as patterns_router
from Fast_Swarm.System.Routers import system_router, taskmaster_router
from Fast_Swarm.System.Services.orchestrator import get_orchestrator
from Fast_Swarm.System.Services.taskmaster_service import ComponentStatus, get_taskmaster
from Fast_Swarm.Tests.Router import router as test_runner_router
from Fast_Swarm.Trades.Routers import trade_router as trades_router
from Fast_Swarm.Trading.Routers import trading_router

# =============================================================================
# REMOVED: Separate concurrent loops (evolution_loop, pattern_discovery_loop,
# pattern_backtest_loop) - these caused resource contention.
#
# REPLACED WITH: BacktestOrchestrator - runs phases sequentially:
# 1. Load windows ONCE from pool
# 2. Test batch of patterns on those windows
# 3. Test batch of agents on those SAME windows (reusing preloaded data)
# 4. Run evolution cycle
# 5. Run pattern discovery
# 6. Cooldown, then repeat
#
# P0 (Data Collection) runs independently - never blocked by P2 operations.
# =============================================================================


async def quote_heartbeat_alarm_loop(tracked_symbols: list[str]):
    """
    DATA-1: Heartbeat alarm — logs a warning if any tracked symbol has been
    silent for QUOTE_HEARTBEAT_ALARM_SECONDS (60s). Runs every 30 seconds.

    This is a canary for broken WebSocket feeds that pass connection checks
    but stop delivering data (the 2026-04-02 silent decay pattern).
    """
    import time

    from Fast_Swarm.Dependencies import get_stream_manager
    from Fast_Swarm.Trading.data_freshness import QUOTE_HEARTBEAT_ALARM_SECONDS

    await asyncio.sleep(60)  # wait for first ticks to arrive

    while True:
        try:
            sm = get_stream_manager()
            now = time.monotonic()
            for symbol in tracked_symbols:
                last = sm.get_last_quote_at(symbol)
                if last is None:
                    logger.warning("[Heartbeat] No quote ever received for %s", symbol)
                elif now - last > QUOTE_HEARTBEAT_ALARM_SECONDS:
                    logger.warning(
                        "[Heartbeat] Quote silence for %s: %.0fs (threshold %.0fs) -- WebSocket may be stale",
                        symbol,
                        now - last,
                        QUOTE_HEARTBEAT_ALARM_SECONDS,
                    )
        except Exception as exc:
            logger.error("[Heartbeat] alarm loop error: %s", exc)
        await asyncio.sleep(30)


async def window_pool_refresh_loop():
    """
    Background loop to refresh window pool daily at 3am.

    Checks coverage thresholds and generates new windows only for
    pairs that fall below targets (e.g., when new data is added).
    """
    from datetime import datetime
    from datetime import time as dt_time

    # Wait for initial setup
    await asyncio.sleep(300)  # 5 minutes

    while True:
        try:
            now = datetime.now()
            # Calculate seconds until 3am
            target = datetime.combine(now.date(), dt_time(3, 0))
            if now >= target:
                # Already past 3am today, wait until tomorrow
                target = datetime.combine(now.date() + timedelta(days=1), dt_time(3, 0))

            wait_seconds = (target - now).total_seconds()
            print(f"[Window Pool] Next refresh at 3am ({wait_seconds / 3600:.1f} hours)")
            await asyncio.sleep(wait_seconds)

            # Refresh window pool
            print("[Window Pool] Starting daily refresh...")
            result = await refresh_window_pool()
            print(
                f"[Window Pool] Refresh complete: {result.get('status')}, "
                f"+{result.get('windows_added', 0)} windows, "
                f"pool size: {result.get('pool_size', 0)}"
            )

        except Exception as e:
            print(f"[Window Pool] Error: {e}")
            await asyncio.sleep(3600)  # Retry in 1 hour


async def enrichment_loop():
    """
    Background loop that continuously enriches new candles with indicators.

    Runs every 5 minutes. Picks up candles where derived_computed_at IS NULL
    and computes RSI, MACD, Bollinger Bands, etc. using calculate_indicators_fast().

    This bridges the gap between the backfill service (which writes raw OHLCV)
    and paper trading (which needs enriched indicators).
    """
    import logging

    logger = logging.getLogger(__name__)
    logger.info("[Enrichment] Starting continuous enrichment loop...")

    await asyncio.sleep(120)  # Wait 2 min for system to stabilize

    while True:
        try:
            from Fast_Swarm.Infrastructure.Services.indicator_enrichment_service import run_enrichment

            await run_enrichment(
                skip_symbols=set(),
                batch_size=1000,
                batch_delay=0.1,
                pair_delay=0.5,
            )
        except Exception as e:
            logger.error("[Enrichment] Loop error: %s", e)

        await asyncio.sleep(300)  # Run every 5 minutes


async def candle_poll_loop():
    """
    Self-healing REST candle poll loop.

    Supplements the WebSocket pipeline (which builds candles from live
    ticks). This loop fills gaps from WS reconnects, server downtime,
    or missed candles, and provides warmup history for newly-added
    symbols. Fetches 1m candles from Binance US REST and rolls up
    locally to 5m/15m/1h/4h/1d. Adapts lookback to staleness so
    multi-hour downtime is recovered automatically without a restart.
    """
    import logging
    import time as _time

    from Fast_Swarm.Infrastructure.Services.backfill_service import (
        BackfillService,
        BackfillTask,
        BackfillPriority,
    )
    from Fast_Swarm.Database import async_session_maker
    from sqlalchemy import text as _text

    logger = logging.getLogger(__name__)

    TF_SECONDS = {"5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
    MIN_CANDLES = 1000
    POLL_INTERVAL = 60
    STALENESS_BUFFER_MS = 3600 * 1000  # 1 hour buffer beyond the gap

    logger.info("[CandlePoll] Starting self-healing REST candle poll loop...")
    await asyncio.sleep(POLL_INTERVAL)

    svc = BackfillService()

    while True:
        try:
            symbols_to_poll = ["BTC", "ETH", "SOL"]

            async with async_session_maker() as poll_session:
                import json as _json

                result = await poll_session.execute(
                    _text("""
                        SELECT DISTINCT symbols FROM paper_trading_sessions
                        WHERE NOT paused
                    """)
                )
                for row in result.fetchall():
                    raw = row[0]
                    try:
                        syms = _json.loads(raw) if isinstance(raw, str) else (raw if isinstance(raw, list) else [raw])
                    except (ValueError, TypeError):
                        syms = [raw] if raw else []
                    for s in syms:
                        base = str(s).replace("-USDT", "").replace("-USD", "").replace("USDT", "")
                        if base and base not in symbols_to_poll:
                            symbols_to_poll.append(base)

            now_ms = int(_time.time() * 1000)

            for sym in symbols_to_poll:
                try:
                    # --- Staleness check: how far behind is this symbol? ---
                    async with async_session_maker() as stale_session:
                        stale_result = await stale_session.execute(
                            _text("""
                                SELECT EXTRACT(EPOCH FROM MAX(time)) * 1000
                                FROM enhanced_candles
                                WHERE symbol = :sym AND timeframe = '1m'
                            """),
                            {"sym": sym},
                        )
                        row = stale_result.fetchone()
                        latest_ms = row[0] if row and row[0] else 0

                    gap_ms = now_ms - int(latest_ms) if latest_ms else now_ms
                    lookback_ms = max(MIN_CANDLES * 60000, gap_ms + STALENESS_BUFFER_MS)

                    # --- Fetch 1m candles (paginated automatically) ---
                    task = BackfillTask(
                        symbol=sym,
                        timeframe="1m",
                        exchange="binance",
                        start_ts=now_ms - lookback_ms,
                        end_ts=now_ms,
                        priority=BackfillPriority.CRITICAL,
                    )
                    candles_1m = await svc.fetch_ohlcv(task)

                    if not candles_1m:
                        logger.debug("[CandlePoll] %s 1m: no candles returned", sym)
                        continue

                    # --- Local rollup to higher timeframes ---
                    candles_all = list(candles_1m)

                    # Group 1m candles into higher-timeframe buckets
                    for tf, seconds in TF_SECONDS.items():
                        bucket_ms = seconds * 1000
                        buckets: dict[int, dict] = {}

                        for c in candles_1m:
                            # c["time"] is a datetime; convert back to ms
                            c_ts_ms = int(c["time"].timestamp() * 1000)
                            bucket_key = (c_ts_ms // bucket_ms) * bucket_ms

                            if bucket_key not in buckets:
                                buckets[bucket_key] = {
                                    "time": _time_ms_to_datetime(bucket_key),
                                    "symbol": sym,
                                    "timeframe": tf,
                                    "exchange": "binance",
                                    "open": c["open"],
                                    "high": c["high"],
                                    "low": c["low"],
                                    "close": c["close"],
                                    "volume": c["volume"],
                                }
                            else:
                                b = buckets[bucket_key]
                                b["high"] = max(b["high"], c["high"])
                                b["low"] = min(b["low"], c["low"])
                                b["close"] = c["close"]
                                b["volume"] += c["volume"]

                        candles_all.extend(buckets.values())

                    # --- Upsert everything ---
                    inserted, _ = await svc.store_candles_batch(candles_all)
                    if inserted > 0:
                        logger.debug(
                            "[CandlePoll] %s: +%d rows (1m=%d, rolled=%d)",
                            sym,
                            inserted,
                            len(candles_1m),
                            len(candles_all) - len(candles_1m),
                        )

                except Exception:
                    logger.debug("[CandlePoll] Fetch failed for %s", sym, exc_info=True)

        except Exception as e:
            logger.error("[CandlePoll] Loop error: %s", e, exc_info=True)

        await asyncio.sleep(POLL_INTERVAL)


def _time_ms_to_datetime(ms: int):
    from datetime import UTC, datetime

    return datetime.fromtimestamp(ms / 1000, tz=UTC)


async def get_latest_enriched_candle(session, symbol: str, timeframe: str = "1h") -> dict | None:
    """
    Fetch the most recent candle with all indicators computed.

    If the latest candle in DB doesn't have base indicators (rsi_14, ema_21, etc.),
    fetches a window of 250 candles and computes indicators on-the-fly using
    calculate_indicators_fast(). This ensures paper trading always has indicator
    data even for newly-collected candles.

    Args:
        session: AsyncSession
        symbol: e.g., "BTCUSDT" or "BTC"
        timeframe: e.g., "1h", "1m"

    Returns:
        Dict with OHLCV + all indicator columns, or None if not found
    """
    import pandas as pd
    from sqlalchemy import text

    # Normalize symbol (handle both "BTC" and "BTCUSDT" and "BTC-USDT")
    base_symbol = symbol.replace("-", "").replace("USDT", "").replace("USD", "")
    symbol_patterns = [symbol, f"{base_symbol}USDT", f"{base_symbol}-USD", base_symbol]

    # First try: get latest candle and check if it has indicators
    query = text("""
        SELECT * FROM enhanced_candles
        WHERE symbol = ANY(:symbols)
          AND timeframe = :timeframe
        ORDER BY time DESC
        LIMIT 1
    """)

    result = await session.execute(query, {"symbols": symbol_patterns, "timeframe": timeframe})
    row = result.mappings().first()

    if not row:
        return None

    candle = dict(row)

    # Decimal/float coercion: PostgreSQL numeric columns come back as
    # Decimal but all downstream consumers (paper trading, pattern matching)
    # expect float.  Convert once at the source so callers never see Decimal.
    from decimal import Decimal as _Dec

    for _ck, _cv in candle.items():
        if isinstance(_cv, _Dec):
            candle[_ck] = float(_cv)

    # DR 2026-04-06: freshness guard. Without this, paper trading happily reads
    # 4-day-old candles when enrichment is broken (the 2026-04-02 incident).
    # DATA-1: tightened from 5x timeframe to 1x timeframe + 30s buffer so a
    # single missed candle does not silently poison a full 5-candle window.
    _tf_seconds = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
    _max_age = _tf_seconds.get(timeframe, 3600) + 30
    _candle_time = candle.get("time")
    if _candle_time is not None:
        try:
            from datetime import datetime as _dt

            _now = _dt.now(UTC)
            _age = (
                _now - _candle_time.replace(tzinfo=UTC) if _candle_time.tzinfo is None else _now - _candle_time
            ).total_seconds()
            if _age > _max_age:
                print(
                    f"[Stale Candle] {symbol} {timeframe}: latest is {_age:.0f}s old (max {_max_age}s) — refusing to serve stale data"
                )
                return None
        except Exception as _e:
            print(f"[Stale Candle] freshness check error for {symbol} {timeframe}: {_e}")

    # Check if ALL key base indicators are populated (not just a few)
    # Previously, backtest enrichment mapped ATR incorrectly, so atr_14 might be NULL
    key_indicators = ["rsi_14", "ema_21", "atr_14", "adx_14", "macd_line"]
    if all(candle.get(k) is not None for k in key_indicators):
        # All key indicators present - return as-is
        return candle

    # Base indicators missing - fetch window and compute on-the-fly
    window_query = text("""
        SELECT time, open, high, low, close, volume
        FROM enhanced_candles
        WHERE symbol = ANY(:symbols)
          AND timeframe = :timeframe
        ORDER BY time DESC
        LIMIT 250
    """)

    window_result = await session.execute(window_query, {"symbols": symbol_patterns, "timeframe": timeframe})
    rows = window_result.fetchall()

    if len(rows) < 20:
        # Not enough data to compute indicators
        return candle

    # Build DataFrame (reverse to chronological order)
    df = pd.DataFrame(list(reversed(rows)), columns=["time", "open", "high", "low", "close", "volume"])
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Compute indicators
    try:
        from Fast_Swarm.Infrastructure.Services.indicator_calculation_service import calculate_indicators_fast

        df = calculate_indicators_fast(df, verbose=False)

        # Rename columns to match DB column names
        col_renames = {
            "MACD_12_26_9": "macd_line",
            "MACDs_12_26_9": "macd_signal",
            "MACDh_12_26_9": "macd_histogram",
            "BBL_20_2.0": "bb_lower",
            "BBM_20_2.0": "bb_middle",
            "BBU_20_2.0": "bb_upper",
            "BBB_20_2.0": "bb_width",
            "BBP_20_2.0": "bb_percent",
            "STOCHk_14_3_3": "stoch_k",
            "STOCHd_14_3_3": "stoch_d",
            "STOCHRSIk_14_14_3_3": "stochrsi_k",
            "STOCHRSId_14_14_3_3": "stochrsi_d",
            "DMP_14": "plus_di",
            "DMN_14": "minus_di",
            "ATRr_7": "atr_7",
            "ATRr_14": "atr_14",
            "NATR_14": "natr_14",
            "TRUERANGE_14": "true_range",
            "AROONU_14": "aroon_up",
            "AROOND_14": "aroon_down",
            "AROONOSC_14": "aroon_osc",
            "CCI_14": "cci_14",
            "WILLR_14": "willr_14",
            "ROC_10": "roc_10",
            "CMF_20": "cmf_20",
            "MFI_14": "mfi_14",
            "EMV_14": "emv_14",
            "VHF_28": "vhf_28",
            "TRIX_14": "trix",
            "CMO_14": "cmo_14",
            "FISHERTs_9_1": "fisher_signal",
            "FISHERT_9_1": "fisher",
            "UO_7_14_28": "uo",
            "SUPERTd_7_3.0": "supertrend_direction",
            "TSI_25_13": "tsi",
            "SMI_13_25_13": "smi",
            "MOM_10": "mom_10",
        }
        df.columns = [c.lower() if c not in col_renames else c for c in df.columns]
        df.rename(columns={k: v for k, v in col_renames.items() if k in df.columns}, inplace=True)

        # Get the last row (most recent candle with all indicators)
        last_row = df.iloc[-1].to_dict()

        # Merge with original candle data (preserve DB fields like exchange, symbol, timeframe)
        # Filter out NaN values (pandas NaN is not None, need explicit check)
        enriched = {**candle}
        for k, v in last_row.items():
            if k == "time":
                continue
            if v is None:
                continue
            try:
                if pd.isna(v):
                    continue
            except (TypeError, ValueError):
                pass  # Non-numeric values (strings etc.) can't be checked with isna
            enriched[k] = v

        # Also compute derived indicators
        from Fast_Swarm.Infrastructure.Services.indicator_enrichment_service import compute_derived_for_candle

        derived = compute_derived_for_candle(enriched)
        enriched.update(derived)

        # Persist the on-the-fly computed indicators back to DB so the
        # enrichment loop doesn't have to redo them. Best-effort: if the
        # write fails, we still return the enriched dict for immediate use.
        try:
            import math as _math
            from datetime import datetime as _dt
            from decimal import Decimal as _Decimal

            persist_cols = {}
            skip_keys = {
                "time",
                "exchange",
                "symbol",
                "timeframe",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "enriched_at",
                "derived_computed_at",
            }
            try:
                _VALID_COLS = get_latest_enriched_candle._VALID_COLS
            except AttributeError:
                from sqlalchemy import text as _col_text

                _col_result = await session.execute(
                    _col_text(
                        "SELECT column_name FROM information_schema.columns WHERE table_name = 'enhanced_candles'"
                    )
                )
                get_latest_enriched_candle._VALID_COLS = {r[0] for r in _col_result.fetchall()}
                _VALID_COLS = get_latest_enriched_candle._VALID_COLS
            for k, v in enriched.items():
                if k in skip_keys:
                    continue
                if k not in _VALID_COLS:
                    continue
                if v is None:
                    continue
                try:
                    if _math.isnan(float(v)):
                        continue
                except (TypeError, ValueError):
                    pass
                try:
                    persist_cols[k] = float(v)
                except (TypeError, ValueError):
                    if isinstance(v, str):
                        persist_cols[k] = v
            if persist_cols:
                import logging as _pl

                _pl.getLogger(__name__).info(
                    "[OnTheFly] Persisting %d indicators for %s %s",
                    len(persist_cols),
                    candle.get("symbol"),
                    candle.get("timeframe"),
                )
                set_parts = [f'"{k}" = :v_{k.replace(".", "_")}' for k in persist_cols]
                set_parts.append("enriched_at = NOW()")
                set_parts.append("derived_computed_at = NOW()")
                params = {f"v_{k.replace('.', '_')}": v for k, v in persist_cols.items()}
                params["p_time"] = candle.get("time")
                params["p_exchange"] = candle.get("exchange")
                params["p_symbol"] = candle.get("symbol")
                params["p_timeframe"] = candle.get("timeframe")
                _pl.getLogger(__name__).info(
                    "[OnTheFly] WHERE time=%s exchange=%s symbol=%s tf=%s",
                    params["p_time"],
                    params["p_exchange"],
                    params["p_symbol"],
                    params["p_timeframe"],
                )
                update_sql = text(f"""
                    UPDATE enhanced_candles
                    SET {", ".join(set_parts)}
                    WHERE time = :p_time
                      AND exchange = :p_exchange
                      AND symbol = :p_symbol
                      AND timeframe = :p_timeframe
                      AND enriched_at IS NULL
                """)
                result = await session.execute(update_sql, params)
                _pl.getLogger(__name__).info(
                    "[OnTheFly] Updated %d rows", result.rowcount if hasattr(result, "rowcount") else "?"
                )
                await session.commit()
        except Exception as _persist_err:
            import logging as _persist_log

            _persist_log.getLogger(__name__).warning("[OnTheFly] Persist failed: %s", _persist_err)

        return enriched

    except Exception as e:
        import logging

        logging.getLogger(__name__).warning(f"[Paper Trading] On-the-fly indicator computation failed: {e}")
        return candle


async def _meta_get(key: str) -> str | None:
    """Read a single value from paper_trading_meta by key."""
    import logging as _logging
    from sqlalchemy import text as _text
    from Fast_Swarm.Database import async_session_maker
    try:
        async with async_session_maker() as session:
            result = await session.execute(
                _text("SELECT value FROM paper_trading_meta WHERE key = :key"),
                {"key": key},
            )
            row = result.first()
            return row[0] if row else None
    except Exception as e:
        _logging.getLogger(__name__).warning("[Meta] Read failed for key=%s: %s", key, e)
    return None


async def _meta_set(key: str, value: str) -> None:
    """Upsert a single key/value into paper_trading_meta."""
    import logging as _logging
    from sqlalchemy import text as _text
    from Fast_Swarm.Database import async_session_maker
    try:
        async with async_session_maker() as session:
            await session.execute(_text("""
                INSERT INTO paper_trading_meta (key, value, updated_at)
                VALUES (:key, :value, NOW())
                ON CONFLICT (key) DO UPDATE SET value = :value, updated_at = NOW()
            """), {"key": key, "value": value})
            await session.commit()
    except Exception as e:
        _logging.getLogger(__name__).error("[Meta] Write failed for key=%s: %s", key, e)


async def _meta_delete(key: str) -> None:
    """Delete a key from paper_trading_meta."""
    import logging as _logging
    from sqlalchemy import text as _text
    from Fast_Swarm.Database import async_session_maker
    try:
        async with async_session_maker() as session:
            await session.execute(
                _text("DELETE FROM paper_trading_meta WHERE key = :key"),
                {"key": key},
            )
            await session.commit()
    except Exception as e:
        _logging.getLogger(__name__).warning("[Meta] Delete failed for key=%s: %s", key, e)


async def _get_last_alive() -> datetime | None:
    """Return the last recorded heartbeat timestamp, or None on first run."""
    raw = await _meta_get("last_alive_at")
    if raw:
        try:
            return datetime.fromisoformat(raw)
        except ValueError:
            pass
    return None


async def _record_heartbeat() -> None:
    await _meta_set("last_alive_at", datetime.now(UTC).isoformat())


async def get_enriched_candle_at(session, symbol: str, timeframe: str, at_timestamp) -> dict | None:
    """Like get_latest_enriched_candle but returns the candle at/before a specific timestamp.

    Used by walk-forward warmup to replay historical candles without the freshness guard.
    """
    from sqlalchemy import text

    base_symbol = symbol.replace("-", "").replace("USDT", "").replace("USD", "")
    symbol_patterns = [symbol, f"{base_symbol}USDT", f"{base_symbol}-USD", base_symbol]

    query = text("""
        SELECT * FROM enhanced_candles
        WHERE symbol = ANY(:symbols)
          AND timeframe = :timeframe
          AND time <= :at_time
        ORDER BY time DESC
        LIMIT 1
    """)
    result = await session.execute(query, {
        "symbols": symbol_patterns,
        "timeframe": timeframe,
        "at_time": at_timestamp,
    })
    row = result.mappings().first()
    if not row:
        return None

    from decimal import Decimal as _Dec
    candle = dict(row)
    for k, v in candle.items():
        if isinstance(v, _Dec):
            candle[k] = float(v)
    return candle


async def paper_trading_warmup(max_days_back: int = 180) -> None:
    """Walk-forward warmup: replay historical candles with the full roster pipeline.

    Starts with an empty roster, runs a historical roster sync at the start of
    each day (regime detection at that historical timestamp -> alpha rank ->
    roster select -> apply), lets those agents trade the day's candles, and
    repeats. This mirrors exactly how the live system operates, allowing
    observation of which agents get selected, how they perform, and whether
    the full pipeline generates alpha.

    On first-ever run: replays up to max_days_back (6 months) of candles.
    On resume (checkpoint): continues from last completed day.
    On quick restart (<2 min after last heartbeat): skips warmup entirely.
    """
    import logging
    from datetime import timedelta

    from sqlalchemy import text as _text

    from Fast_Swarm.Agents.Services.alpha_ranking_service import get_alpha_ranking
    from Fast_Swarm.Agents.Services.roster_selection_service import get_roster_selection
    from Fast_Swarm.Agents.Services.template_instantiation_service import get_template_instantiation
    from Fast_Swarm.Database import async_session_maker
    from Fast_Swarm.Infrastructure.Services.regime_detection_service import get_regime_detection
    from Fast_Swarm.Infrastructure.Services.bear_protection_service import (
        Regime as _WuRegime, RegimeConfig as _WuRegimeConfig, RegimeState as _WuRegimeState,
    )
    from Fast_Swarm.Infrastructure.Services.bear_state_service import get_bear_state_service
    from Fast_Swarm.Trading.Services.agent_paper_trading_service import paper_trading_service
    from Fast_Swarm.Trading.Services.portfolio_manager import get_portfolio_manager
    from Fast_Swarm.Trading.Services.roster_sync_service import make_roster_sync_service

    logger = logging.getLogger(__name__)

    now = datetime.now(UTC)
    # Replay timeframe: 1m is 1440 candles/day (~734k over 510d -> days to finish).
    # Default to 1h (24/day, ~60x faster) so the walk-forward warmup completes in
    # a reasonable time; override via WARMUP_TIMEFRAME (1m/5m/15m/1h/4h/1d).
    import os as _os

    _wu_tf = _os.getenv("WARMUP_TIMEFRAME", "1h")
    _wu_per_day = {"1m": 1440, "5m": 288, "15m": 96, "1h": 24, "4h": 6, "1d": 1}.get(_wu_tf, 24)
    warmup_checkpoint_raw = await _meta_get("warmup_checkpoint_day")

    if warmup_checkpoint_raw is not None:
        checkpoint_date = datetime.fromisoformat(warmup_checkpoint_raw).replace(tzinfo=UTC)
        # Skip warmup if checkpoint is very recent (container just restarted briefly)
        if (now - checkpoint_date).total_seconds() < 120:
            logger.info("[Warmup] Checkpoint is very recent — skipping warmup")
            return
        gap_days = min((now - checkpoint_date).days + 1, max_days_back)
        start_dt = checkpoint_date
        warmup_label = f"resumed from checkpoint {checkpoint_date.date()} ({gap_days}d remaining)"
        logger.info("[Warmup] Resuming from checkpoint: %s", checkpoint_date.date())
    else:
        gap_days = max_days_back
        start_dt = now - timedelta(days=max_days_back)
        warmup_label = f"full {max_days_back}-day walk-forward warmup"

    # Quick probe: does enriched BTC data exist for this period?
    async with async_session_maker() as session:
        probe = await session.execute(_text("""
            SELECT 1 FROM enhanced_candles
            WHERE symbol = 'BTC' AND timeframe = :tf AND exchange = 'binance'
              AND time >= :start AND rsi_14 IS NOT NULL
            LIMIT 1
        """), {"start": start_dt, "tf": _wu_tf})
        if not probe.first():
            logger.warning("[Warmup] No enriched %s BTC candles for period — skipping", _wu_tf)
            return

    # Fresh start: clear all existing sessions/roster so warmup builds from scratch.
    paper_trading_service.clear_all_positions()
    async with async_session_maker() as session:
        await session.execute(_text("DELETE FROM live_roster_current"))
        await session.execute(_text("""
            UPDATE paper_trading_sessions SET state = 'stopped'
            WHERE agent_id LIKE 'live-%'
        """))
        stale = (await session.execute(_text("""
            UPDATE live_trades_unified
               SET exit_time=entry_time, exit_price=entry_price,
                   pnl_pct=0, pnl_usd=0, status='closed',
                   exit_reason='warmup_reset', updated_at=NOW()
             WHERE source='paper' AND exit_time IS NULL
        """))).rowcount
        await session.commit()
    if stale:
        logger.info("[Warmup] Closed %d stale open positions", stale)

    portfolio = get_portfolio_manager()
    portfolio.reset()

    # Block the background roster_sync_loop during warmup (it would overwrite
    # historical selections with current-condition selections).
    await _meta_set("warmup_in_progress", "true")

    # Build roster pipeline services (reused for every daily sync).
    regime_svc = get_regime_detection()
    alpha_svc = get_alpha_ranking()
    roster_svc = get_roster_selection()
    instantiation_svc = get_template_instantiation()
    sync_svc = make_roster_sync_service(paper_trading_service, instantiation_svc)

    total_candles = gap_days * _wu_per_day
    logger.info("[Warmup] Starting %s from %s | ~%d %s candles over %d days",
                warmup_label, start_dt.date(), total_candles, _wu_tf, gap_days)
    logger.info("[Warmup] Portfolio seed: $%.0f (per-agent budget = equity / roster size)", portfolio.initial_balance)

    processed = 0
    trades_opened = 0
    trades_closed = 0
    current_day = start_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    end_dt = datetime.now(UTC)

    # Bear state starts NEUTRAL; apply_historical updates it each day via hysteresis.
    _wu_cfg = _WuRegimeConfig()
    warmup_bear_state: _WuRegimeState = _WuRegimeState(
        regime=_WuRegime.NEUTRAL,
        max_position=_wu_cfg.neutral_max,
        triggered_by="warmup_default",
        since=start_dt,
    )

    try:
        while current_day < end_dt:
            day_end = current_day + timedelta(days=1)

            # --- Daily roster sync using historical regime at this day's open ---
            try:
                async with async_session_maker() as rs_session:
                    obs = await regime_svc.detect(rs_session, as_of_time=current_day)
                    ranked = await alpha_svc.rank(rs_session, obs.probabilities)
                    picks = await roster_svc.select(rs_session, ranked, obs)
                    report = await sync_svc.apply(rs_session, picks)
                if report.started or report.stopped or report.winding_down:
                    logger.info(
                        "[Warmup] Day %s | regime bp=%s | roster: +%d -%d ~%d | %d active agents",
                        current_day.date(), obs.bear_protection,
                        len(report.started), len(report.stopped), len(report.winding_down),
                        len(paper_trading_service.get_all_active_agents()),
                    )
                elif processed == 0:
                    logger.info(
                        "[Warmup] Day %s | regime bp=%s probs=%s | %d active agents (kept=%d)",
                        current_day.date(), obs.bear_protection,
                        {k: round(v, 2) for k, v in obs.probabilities.items()},
                        len(paper_trading_service.get_all_active_agents()),
                        len(report.kept),
                    )
                # Apply hysteresis anchored to the simulated day so the window
                # reads historical observations at the correct simulated time.
                try:
                    warmup_bear_state = await get_bear_state_service().apply_historical(
                        rs_session, as_of=current_day
                    )
                except Exception as _bse:
                    logger.warning("[Warmup] bear_state apply_historical failed: %s", _bse)
            except Exception as rs_err:
                logger.warning("[Warmup] Roster sync failed for %s: %s", current_day.date(), rs_err)

            # Refresh agent list after potential roster changes; update per-agent budget
            active_agents = paper_trading_service.get_all_active_agents()
            if active_agents:
                portfolio.update_roster_size(len(active_agents))
            agent_symbols: dict[str, list[str]] = {
                aid: info.get("symbols", []) for aid, info in active_agents.items()
            }
            all_symbols: set[str] = set()
            for syms in agent_symbols.values():
                all_symbols.update(syms)

            if not active_agents:
                logger.debug("[Warmup] No active agents on %s — skipping day", current_day.date())
                current_day = day_end
                continue

            # Fetch timestamps for this day
            async with async_session_maker() as session:
                await session.execute(_text("SET LOCAL statement_timeout = '60s'"))
                ts_result = await session.execute(_text("""
                    SELECT time FROM enhanced_candles
                    WHERE symbol = 'BTC' AND timeframe = :tf AND exchange = 'binance'
                      AND time >= :day_start AND time < :day_end
                      AND rsi_14 IS NOT NULL
                    ORDER BY time ASC
                """), {"day_start": current_day, "day_end": day_end, "tf": _wu_tf})
                day_timestamps = [r[0] for r in ts_result.fetchall()]

            if not day_timestamps:
                current_day = day_end
                continue

            # Evaluate candles for this day
            async with async_session_maker() as session:
                for ts in day_timestamps:
                    candle_cache: dict[str, dict] = {}
                    for symbol in all_symbols:
                        candle = await get_enriched_candle_at(session, symbol, _wu_tf, ts)
                        if candle and candle.get("close"):
                            candle_cache[symbol] = candle

                    for agent_id, info in active_agents.items():
                        if info.get("paused"):
                            continue
                        for symbol in agent_symbols.get(agent_id, []):
                            candle = candle_cache.get(symbol)
                            if not candle:
                                continue
                            current_price = candle.get("close", 0.0)
                            if current_price <= 0:
                                continue
                            regime = candle.get("regime", "unknown")
                            try:
                                result = await paper_trading_service.evaluate_and_trade(
                                    session=session,
                                    agent_id=agent_id,
                                    symbol=symbol,
                                    current_price=current_price,
                                    candle_data=candle,
                                    regime=regime,
                                    as_of_time=ts,
                                    bear_state=warmup_bear_state,
                                )
                                if result:
                                    action = result.get("action", result.get("status", ""))
                                    if action == "open":
                                        trades_opened += 1
                                    elif action == "close":
                                        trades_closed += 1
                            except Exception as e:
                                try:
                                    await session.rollback()
                                except Exception:
                                    pass
                                logger.warning("[Warmup] Error %s/%s@%s: %s", agent_id[:8], symbol, ts, e)

                    processed += 1
                    if processed % 2000 == 0:
                        stats = portfolio.get_stats()
                        logger.info(
                            "[Warmup] %d/%d candles (day %s) | opened=%d closed=%d | equity=$%.0f (%.1f%%)",
                            processed, total_candles, current_day.date(),
                            trades_opened, trades_closed,
                            stats["equity"], stats["pct_return"],
                        )
                        await _meta_set("warmup_checkpoint_day", current_day.isoformat())

            current_day = day_end

    finally:
        await _meta_delete("warmup_in_progress")

    stats = portfolio.get_stats()
    logger.info(
        "[Warmup] Complete: %d candles, %d trades opened, %d closed | equity=$%.0f (%.1f%% return)",
        processed, trades_opened, trades_closed, stats["equity"], stats["pct_return"],
    )
    await _meta_delete("warmup_checkpoint_day")


async def paper_trading_loop():
    """
    Background loop that evaluates paper trading agents against live market data.

    Runs every 15 seconds (evaluates on 1m candles for fast signals).
    Gets latest enriched candle from DB, evaluates patterns, places trades.

    Note: Bear protection is checked inside evaluate_and_trade() - agents in
    DEFENSIVE mode will have positions force-closed and new entries blocked.
    """
    import logging

    from Fast_Swarm.Database import async_session_maker
    from Fast_Swarm.Trading.Services.agent_paper_trading_service import paper_trading_service

    logger = logging.getLogger(__name__)
    logger.info("[Paper Trading] Starting background trading loop...")

    # Clear stale meta so post-warmup wait always catches a fresh live sync.
    await _meta_delete("roster_sync_last_completed_at")

    # Wait for system to stabilize (DB, WebSockets, etc.)
    await asyncio.sleep(30)

    # Walk-forward warmup: builds roster from scratch using historical regime
    # detection at each day, letting the full pipeline select agents.
    _warmup_ok = False
    try:
        await paper_trading_warmup(max_days_back=510)
        _warmup_ok = True
    except Exception as warmup_err:
        logger.error("[Paper Trading] Warmup failed (continuing live): %s", warmup_err)
    if _warmup_ok:
        await _record_heartbeat()

    # After warmup completes, wait for the live roster_sync_loop to run one full
    # cycle so we have current-condition agents before the live loop begins.
    _live_wait_start = datetime.now(UTC)
    _live_roster_timeout = 420
    logger.info("[Paper Trading] Warmup done — waiting for live roster sync (up to %ds)...",
                _live_roster_timeout)
    while True:
        _elapsed = (datetime.now(UTC) - _live_wait_start).total_seconds()
        if _elapsed >= _live_roster_timeout:
            logger.warning("[Paper Trading] Live roster sync timed out — starting live loop with %d agents",
                           len(paper_trading_service.get_all_active_agents()))
            break
        _last_sync_raw = await _meta_get("roster_sync_last_completed_at")
        if _last_sync_raw:
            try:
                _last_sync_ts = datetime.fromisoformat(_last_sync_raw)
                if _last_sync_ts.tzinfo is None:
                    _last_sync_ts = _last_sync_ts.replace(tzinfo=UTC)
                if _last_sync_ts >= _live_wait_start:
                    logger.info("[Paper Trading] Live roster sync ready — %d agents active",
                                len(paper_trading_service.get_all_active_agents()))
                    break
            except ValueError:
                pass
        await asyncio.sleep(10)

    _heartbeat_counter = 0
    while True:
        try:
            async with async_session_maker() as session:
                active_agents = paper_trading_service.get_all_active_agents()
                from Fast_Swarm.Trading.Services.portfolio_manager import get_portfolio_manager as _get_pm
                _pm_stats = _get_pm().get_stats()
                logger.info(
                    "[Paper Trading] Cycle: %d agents | portfolio equity=$%.0f (%.1f%%) trades=%d",
                    len(active_agents), _pm_stats["equity"], _pm_stats["pct_return"], _pm_stats["trade_count"],
                )

                if not active_agents:
                    await asyncio.sleep(60)
                    continue

                # Pre-fetch candle data ONCE per symbol (shared across all agents)
                all_symbols = set()
                for info in active_agents.values():
                    all_symbols.update(info.get("symbols", []))

                candle_cache = {}
                for symbol in all_symbols:
                    try:
                        candle = None
                        for base_tf in ["1m", "5m", "15m", "1h"]:
                            candle = await get_latest_enriched_candle(session, symbol, timeframe=base_tf)
                            if candle and candle.get("close"):
                                break
                        if candle:
                            for tf in ["5m", "15m", "1h", "4h", "1d"]:
                                tf_candle = await get_latest_enriched_candle(session, symbol, timeframe=tf)
                                if tf_candle:
                                    for key, val in tf_candle.items():
                                        if val is not None and key not in (
                                            "time",
                                            "exchange",
                                            "symbol",
                                            "timeframe",
                                            "open",
                                            "high",
                                            "low",
                                            "close",
                                            "volume",
                                        ):
                                            candle[f"{key}_{tf}"] = val
                            # Multi-TF aggregator for bear protection
                            from Fast_Swarm.Infrastructure.Services.multi_tf_aggregator_service import (
                                get_multi_tf_indicators,
                            )

                            try:
                                base_symbol = symbol.replace("-USDT", "").replace("-USD", "")
                                mtf = await get_multi_tf_indicators(session, base_symbol, "binance")
                                candle.update(mtf)
                            except Exception:
                                pass

                            candle_cache[symbol] = candle
                    except Exception as e:
                        logger.error(f"[Paper Trading] Failed to fetch {symbol}: {e}")

                # Fetch the current sticky bear-protection regime once per cycle.
                # This is written every 5 min by bear_state_refresh_loop.
                bear_state = None
                try:
                    from Fast_Swarm.Infrastructure.Services.bear_state_service import get_bear_state_service
                    from Fast_Swarm.Infrastructure.Services.bear_protection_service import Regime as _Regime
                    bear_state = await get_bear_state_service().get_current(session)
                    # Stamp all cached candles so downstream logging still has the field.
                    _def_flag = 1 if bear_state.regime == _Regime.DEFENSIVE else 0
                    for _sym_candle in candle_cache.values():
                        if _sym_candle:
                            _sym_candle["defensive_trigger"] = _def_flag
                            _sym_candle["regime"] = bear_state.regime.value
                except Exception as _bs_err:
                    logger.warning("[Paper Trading] Could not fetch bear state: %s", _bs_err)

                for agent_id, info in active_agents.items():
                    if info.get("paused", False):
                        continue

                    symbols = info.get("symbols", [])
                    for symbol in symbols:
                        candle = candle_cache.get(symbol)
                        try:
                            if candle is None:
                                logger.debug(f"[Paper Trading] No candle data for {symbol}")
                                continue

                            # Log indicator availability (first iteration only for each symbol)
                            indicator_keys = [
                                k
                                for k in candle
                                if candle[k] is not None
                                and k
                                not in (
                                    "time",
                                    "exchange",
                                    "symbol",
                                    "timeframe",
                                    "open",
                                    "high",
                                    "low",
                                    "close",
                                    "volume",
                                )
                            ]
                            logger.debug(f"[Paper Trading] {symbol}: {len(indicator_keys)} indicators available")

                            # Determine regime (from bear_state or candle fallback)
                            regime = candle.get("regime", "unknown")
                            current_price = candle.get("close", 0.0)

                            if current_price <= 0:
                                continue

                            # Evaluate and potentially trade
                            indicators_count = (
                                len([k for k in candle if candle[k] is not None]) - 9
                            )  # subtract OHLCV+meta
                            result = await paper_trading_service.evaluate_and_trade(
                                session=session,
                                agent_id=agent_id,
                                symbol=symbol,
                                current_price=current_price,
                                candle_data=candle,
                                regime=regime,
                                bear_state=bear_state,
                            )

                            if result:
                                logger.info(
                                    f"[Paper Trading] {agent_id[:8]} {symbol}: {result.get('action', 'unknown')} @ ${current_price:.0f} ({indicators_count} indicators)"
                                )
                            else:
                                logger.info(
                                    f"[Paper Trading] {agent_id[:8]} {symbol}: hold @ ${current_price:.0f} ({indicators_count} ind, regime={regime})"
                                )

                        except Exception as e:
                            # Rollback so next agent isn't poisoned by this failure
                            try:
                                await session.rollback()
                            except Exception:
                                pass
                            logger.error(f"[Paper Trading] Error for {agent_id[:8]}/{symbol}: {e}")

        except Exception as e:
            logger.error(f"[Paper Trading] Loop error: {e}")

        # Heartbeat: update last_alive_at every ~60s (every 4th 15s loop)
        _heartbeat_counter += 1
        if _heartbeat_counter % 4 == 0:
            await _record_heartbeat()

        await asyncio.sleep(15)


async def live_trading_loop():
    """
    Background loop that evaluates live trading agents against live market data.

    Runs every 15 seconds (evaluates on 1m candles for fast signals).
    Mirrors paper_trading_loop enrichment pipeline with live execution.
    Includes bear protection enrichment (defensive_trigger computation).
    """
    import logging

    from Fast_Swarm.Database import async_session_maker
    from Fast_Swarm.Trading.Services.agent_live_trading_service import get_live_trading_service

    logger = logging.getLogger(__name__)
    logger.info("[LiveTrading] Starting background live trading loop...")

    await asyncio.sleep(35)

    live_service = get_live_trading_service()
    await live_service.initialize()

    while True:
        try:
            async with async_session_maker() as session:
                active_live_agents = live_service.get_all_active_agents()
                logger.info(f"[LiveTrading] Cycle: {len(active_live_agents)} active live agents")

                if not active_live_agents:
                    await asyncio.sleep(15)
                    continue

                all_symbols = set()
                for info in active_live_agents.values():
                    all_symbols.update(info.get("symbols", ["BTCUSDT"]))

                candle_cache = {}
                for symbol in all_symbols:
                    try:
                        candle = None
                        for base_tf in ["1m", "5m", "15m", "1h"]:
                            candle = await get_latest_enriched_candle(session, symbol, timeframe=base_tf)
                            if candle and candle.get("close"):
                                break
                        if candle:
                            for tf in ["5m", "15m", "1h", "4h", "1d"]:
                                tf_candle = await get_latest_enriched_candle(session, symbol, timeframe=tf)
                                if tf_candle:
                                    for key, val in tf_candle.items():
                                        if val is not None and key not in (
                                            "time",
                                            "exchange",
                                            "symbol",
                                            "timeframe",
                                            "open",
                                            "high",
                                            "low",
                                            "close",
                                            "volume",
                                        ):
                                            candle[f"{key}_{tf}"] = val
                            from Fast_Swarm.Infrastructure.Services.multi_tf_aggregator_service import (
                                get_multi_tf_indicators,
                            )

                            try:
                                base_symbol = symbol.replace("-USDT", "").replace("-USD", "")
                                mtf = await get_multi_tf_indicators(session, base_symbol, "binance")
                                candle.update(mtf)
                            except Exception:
                                pass

                            candle_cache[symbol] = candle
                    except Exception as e:
                        logger.error(f"[LiveTrading] Failed to fetch {symbol}: {e}")

                # Fetch sticky bear-protection regime once per cycle.
                live_bear_state = None
                try:
                    from Fast_Swarm.Infrastructure.Services.bear_state_service import get_bear_state_service
                    from Fast_Swarm.Infrastructure.Services.bear_protection_service import Regime as _Regime
                    live_bear_state = await get_bear_state_service().get_current(session)
                    _def_flag = 1 if live_bear_state.regime == _Regime.DEFENSIVE else 0
                    for _sym_candle in candle_cache.values():
                        if _sym_candle:
                            _sym_candle["defensive_trigger"] = _def_flag
                            _sym_candle["regime"] = live_bear_state.regime.value
                except Exception as _bs_err:
                    logger.warning("[LiveTrading] Could not fetch bear state: %s", _bs_err)

                for agent_info in active_live_agents.values():
                    agent_id = agent_info.get("agent_id")
                    symbols = agent_info.get("symbols", ["BTCUSDT"])
                    for symbol in symbols:
                        candle = candle_cache.get(symbol)
                        try:
                            if candle is None:
                                logger.debug(f"[LiveTrading] No candle data for {symbol}")
                                continue

                            current_price = candle.get("close", 0.0)
                            if current_price <= 0:
                                continue

                            regime = candle.get("regime", "unknown")
                            await live_service.evaluate_and_execute(
                                session=session,
                                agent_id=agent_id,
                                symbol=symbol,
                                current_price=current_price,
                                candle_data=candle,
                                regime=regime,
                            )

                        except Exception as e:
                            try:
                                await session.rollback()
                            except Exception:
                                pass
                            logger.error(f"[LiveTrading] Error for {agent_id[:8]}/{symbol}: {e}")

        except Exception as e:
            logger.error(f"[LiveTrading] Loop error: {e}")

        await asyncio.sleep(15)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 0. Ensure Docker and PostgreSQL are running
    print("Starting up CoinSwarm FastAPI...")
    await ensure_database()

    # 1. Startup: Initialize Database
    await init_db()

    # 1.1. Reset evolution global flag (prevents stuck flag after crash)
    reset_evolution_flag()
    print("[Startup] Evolution flag reset (prevents stuck flag after crash)")

    # 1.5. Initialize window pool for backtesting (queries DB for data ranges)
    try:
        await init_window_pool(seed=42)
    except Exception as e:
        print(f"[ERROR] Window pool init failed, cannot start: {e}")
        raise RuntimeError(f"Window pool initialization failed: {e}") from e

    # 2. Configure symbols
    symbols = {
        "binance": ["BTCUSDT", "ETHUSDT", "SOLUSDT"],
        "coinbase": ["BTC-USD", "ETH-USD"],
        "dydx": ["BTC-USD", "ETH-USD", "SOL-USD"],
        "hyperliquid": ["BTC", "ETH", "SOL"],
    }

    # 3. Start Data Collection
    # Link events to collector
    stream_manager.on_trade(data_collector.handle_live_trade)
    stream_manager.on_kline(data_collector.handle_live_kline)
    stream_manager.on_order_book(data_collector.handle_order_book)

    # First: Live Stream
    await stream_manager.start(symbols)

    # Second: Health Check & Backfill
    await data_collector.verify_and_backfill(symbols)

    # Third: Start historical OHLCV backfill in background
    # This fills gaps in BTC/ETH/SOL data for backtesting
    asyncio.create_task(startup_backfill())

    # 3.5: Start indicator enrichment for unenriched candles
    # Processes candles that have OHLCV but no computed indicators (rsi, macd, etc.)
    print("[Startup] Starting indicator enrichment for pending candles...")
    from Fast_Swarm.Infrastructure.Services.indicator_enrichment_service import startup_enrichment

    await startup_enrichment(background=True)

    # 4. Robustness Chaos Loop (disabled - runs random EDD tests periodically)
    # robustness_service.register_test(data_collector._flush_batches)
    # robustness_service.register_test(robustness_service.validate_economic_assumptions)
    # asyncio.create_task(robustness_service.start_chaos_loop())

    # 5. Start Backtest Orchestrator (P2 - sequential pipeline)
    # This replaces the old concurrent loops (evolution_loop, pattern_discovery_loop,
    # pattern_backtest_loop) which caused resource contention.
    #
    # Priority System:
    # - P0: Data collection (above) - runs independently, never blocked
    # - P1: Live trades - not implemented yet
    # - P2: Backtesting/Evolution - handled by orchestrator sequentially
    print("[Startup] Starting backtest orchestrator (P2 sequential pipeline)...")
    orchestrator = get_orchestrator()
    await orchestrator.start()

    # 6. Start Taskmaster (monitors system health, pokes stalled components)
    print("[Startup] Starting Taskmaster monitoring...")
    taskmaster = get_taskmaster()

    # Register the orchestrator as a monitored component
    def orchestrator_health_check():
        """Health check function for the orchestrator."""
        orch = get_orchestrator()
        return {
            "status": ComponentStatus.HEALTHY if orch._running else ComponentStatus.STALLED,
            "last_active_at": orch.state.last_cycle_at,
            "metadata": {
                "current_phase": orch.state.phase.value,
                "cycles_completed": orch.state.cycles_completed,
                "is_running": orch._running,
            },
        }

    taskmaster.register_component(
        component_id="orchestrator", name="Backtest Orchestrator", health_check=orchestrator_health_check
    )

    await taskmaster.start_monitoring()

    # Track background tasks for graceful shutdown
    background_tasks: list[asyncio.Task] = []

    # 7. Start Window Pool Refresh Loop (daily at 3am, low impact)
    print("[Startup] Starting window pool refresh loop...")
    background_tasks.append(asyncio.create_task(window_pool_refresh_loop()))

    # 7.5. DATA-1: Heartbeat alarm -- pages if any tracked symbol is silent > 60s
    _heartbeat_symbols = [s for syms in symbols.values() for s in syms]
    print(f"[Startup] Starting quote heartbeat alarm for {_heartbeat_symbols}...")
    background_tasks.append(asyncio.create_task(quote_heartbeat_alarm_loop(_heartbeat_symbols)))

    # 8. Start Paper Trading Loop (evaluates agents every 15s)
    print("[Startup] Starting paper trading loop...")
    background_tasks.append(asyncio.create_task(paper_trading_loop()))

    # 7.5. Continuous enrichment loop (enriches new candles every 5 minutes)
    print("[Startup] Starting continuous enrichment loop...")
    background_tasks.append(asyncio.create_task(enrichment_loop()))

    # 7.6. Self-healing REST candle polling (staleness-aware, 1m fetch + local rollup)
    print("[Startup] Starting REST candle polling loop...")
    background_tasks.append(asyncio.create_task(candle_poll_loop()))

    # 8.5. Restore live trading sessions from DB
    from Fast_Swarm.Config.trading_mode import (
        TradingExecutionMode,
        resolve_trading_mode,
        get_trading_endpoint,
    )
    from Fast_Swarm.Trading.Services.agent_live_trading_service import get_live_trading_service

    _trading_mode = resolve_trading_mode()
    _trading_endpoint = get_trading_endpoint()
    print(f"[Startup] TRADING_MODE={_trading_mode.value} endpoint={_trading_endpoint or '(none)'}")

    if _trading_mode in (TradingExecutionMode.SANDBOX, TradingExecutionMode.LIVE):
        try:
            live_restore_service = get_live_trading_service()
            await live_restore_service.initialize()
            restored = await live_restore_service.restore_live_sessions()
            print(f"[LiveTrading] Restored {restored} live sessions, syncing positions...")
            await live_restore_service.sync_all_positions()
        except Exception as e:
            print(f"[WARN] Live trading restore failed (may be no active sessions): {e}")

        background_tasks.append(asyncio.create_task(live_trading_loop()))
        print("[LiveTrading] Live trading loop started")
    else:
        print("[LiveTrading] Live trading disabled (TRADING_MODE=paper)")

    # 9. Start Sentiment Collector (Fear & Greed backfill + 4h refresh)
    print("[Startup] Starting sentiment collector...")
    from Fast_Swarm.Infrastructure.Services.sentiment_collector import sentiment_collector_loop

    background_tasks.append(asyncio.create_task(sentiment_collector_loop()))

    # 10. Start Hivemind Scheduler (coopetition loop -- gated behind HIVEMIND_ENABLED=true)
    # Import is gated too: the Hivemind Services cluster is partially merged/diverged
    # (e.g. coach_spawning/elo_transfer cross-imports), so importing it when the
    # feature is off would crash startup. Reconcile the Hivemind cluster before enabling.
    if os.getenv("HIVEMIND_ENABLED", "false").lower() == "true":
        print("[Startup] Starting hivemind scheduler (HIVEMIND_ENABLED=true)...")
        from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import hivemind_scheduler_loop

        background_tasks.append(asyncio.create_task(hivemind_scheduler_loop()))
    else:
        print("[Startup] Hivemind scheduler disabled (HIVEMIND_ENABLED=false)")

    # 11. Start hourly live-roster sync (regime detect -> EA*fitness -> kneedle -> sync)
    # Gated behind ROSTER_SYNC_ENABLED=true. Mutually exclusive with Hivemind:
    # if both flags are set, this loop logs an error and refuses to start.
    print(f"[Startup] Starting roster sync (ROSTER_SYNC_ENABLED={os.getenv('ROSTER_SYNC_ENABLED', 'false')})...")

    async def roster_sync_loop():
        if os.getenv("ROSTER_SYNC_ENABLED", "false").lower() != "true":
            logger.info("[RosterSync] disabled (set ROSTER_SYNC_ENABLED=true to enable)")
            return
        if os.getenv("HIVEMIND_ENABLED", "false").lower() == "true":
            logger.error(
                "[RosterSync] cannot start: HIVEMIND_ENABLED=true. "
                "These two systems are mutually exclusive in v1. "
                "Disable one before enabling the other."
            )
            return

        from Fast_Swarm.Agents.Services.alpha_ranking_service import get_alpha_ranking
        from Fast_Swarm.Agents.Services.roster_selection_service import get_roster_selection
        from Fast_Swarm.Agents.Services.template_instantiation_service import get_template_instantiation
        from Fast_Swarm.Database import async_session_maker
        from Fast_Swarm.Infrastructure.Services.regime_detection_service import get_regime_detection
        from Fast_Swarm.Trading.Services.agent_paper_trading_service import paper_trading_service
        from Fast_Swarm.Trading.Services.roster_sync_service import make_roster_sync_service

        regime_svc = get_regime_detection()
        alpha_svc = get_alpha_ranking()
        roster_svc = get_roster_selection()
        instantiation_svc = get_template_instantiation()
        sync_svc = make_roster_sync_service(paper_trading_service, instantiation_svc)

        await asyncio.sleep(300)  # stabilization delay after container start
        logger.info("[RosterSync] entering hourly loop")

        while True:
            # Skip during warmup — warmup runs its own daily historical roster sync.
            if await _meta_get("warmup_in_progress"):
                logger.debug("[RosterSync] warmup in progress — skipping cycle")
                await asyncio.sleep(60)
                continue

            try:
                async with async_session_maker() as session:
                    obs = await regime_svc.detect(session)
                    logger.info(
                        "[RosterSync] regime detected: bp=%s probabilities=%s",
                        obs.bear_protection,
                        obs.probabilities,
                    )
                    ranked = await alpha_svc.rank(session, obs.probabilities)
                    logger.info("[RosterSync] alpha-ranked %d agents", len(ranked))
                    picks = await roster_svc.select(session, ranked, obs)
                    logger.info("[RosterSync] picked %d agents", len(picks))
                    portfolio.update_roster_size(len(picks))
                    report = await sync_svc.apply(session, picks)
                    logger.info("[RosterSync] sync report: %s", report)
                    await _meta_set(
                        "roster_sync_last_completed_at",
                        datetime.now(UTC).isoformat(),
                    )
            except Exception as exc:
                logger.exception("[RosterSync] cycle failed: %s", exc)
            await asyncio.sleep(3600)

    background_tasks.append(asyncio.create_task(roster_sync_loop()))

    # 12. Bear-state refresh loop: runs RegimeDetectionService every 5 min,
    # applies hysteresis, and upserts bear_protection_state so trading loops
    # can read the sticky regime cheaply (1-row SELECT per tick).
    async def bear_state_refresh_loop():
        from Fast_Swarm.Database import async_session_maker as _bear_sm
        from Fast_Swarm.Infrastructure.Services.bear_state_service import get_bear_state_service
        bear_svc = get_bear_state_service()
        await asyncio.sleep(60)  # wait for candles table to populate on startup
        while True:
            try:
                if not await _meta_get("warmup_in_progress"):
                    async with _bear_sm() as session:
                        state = await bear_svc.refresh(session)
                        logger.info(
                            "[BearState] regime=%s (triggered_by=%s)",
                            state.regime.value, state.triggered_by,
                        )
            except Exception as exc:
                logger.warning("[BearState] refresh failed: %s", exc)
            await asyncio.sleep(300)  # 5 min

    background_tasks.append(asyncio.create_task(bear_state_refresh_loop()))

    from Fast_Swarm.Agents.Services.memory_integration_service import run_review_processor
    from Fast_Swarm.Database import async_session_maker
    background_tasks.append(asyncio.create_task(
        run_review_processor(
            session_factory=async_session_maker,
            interval_seconds=60,
            batch_size=5,
        )
    ))

    # 13. Clean shutdown on SIGTERM (sent by Docker during compose up/restart).
    # RISK-2 is NOT triggered here — it is only raised by the risk management
    # system (drawdown limits, panic endpoint). Exiting immediately avoids the
    # 10-second SIGKILL Docker sends if the process doesn't exit on SIGTERM.
    def _shutdown(signum, frame):
        print(f"[Shutdown] Signal {signum} received, exiting...")
        os._exit(0)

    signal.signal(signal.SIGTERM, _shutdown)

    yield

    # Shutdown logic
    print("Shutting down...")

    # Cancel tracked background tasks
    for task in background_tasks:
        task.cancel()
    results = await asyncio.gather(*background_tasks, return_exceptions=True)
    for task, result in zip(background_tasks, results):
        if isinstance(result, Exception) and not isinstance(result, asyncio.CancelledError):
            logger.warning(f"Background task error during shutdown: {result}")

    # Stop taskmaster first (stops monitoring)
    await taskmaster.stop_monitoring()

    # Stop orchestrator (graceful shutdown of P2 operations)
    await orchestrator.stop()

    await stream_manager.stop()
    await data_collector.flush_all()  # Flush all pending data
    await robustness_service.stop()


app = FastAPI(
    title="CoinSwarm FastAPI",
    description="FastAPI wrapper for Coinswarm trading system",
    version="1.0.0",
    lifespan=lifespan,
    redirect_slashes=False,  # Don't redirect /patterns to /patterns/ (breaks dashboard fetch)
)

# Instrument FastAPI with OpenTelemetry (must be after app creation)
if OTEL_ENABLED:
    try:
        FastAPIInstrumentor.instrument_app(app)
        print("[OTel] FastAPI instrumentation active")
    except Exception as e:
        print(f"[OTel] FastAPI instrumentation failed: {e}")

# Add CORS middleware for dashboard access
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:8080").split(","),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include Routers (all require API key authentication)
from Fast_Swarm.Dependencies.auth import verify_api_key

for _router in [
    agents_router.router,
    evolution_router.router,
    actions_router.router,
    patterns_router.router,
    trades_router.router,
    trading_router.router,
    evolution_monitor_router.router,
    governance_router.router,
    hivemind_router.router,
    market_data_router.router,
    exchanges_router.router,
    sentiment_router.router,
    system_router.router,
    taskmaster_router.router,
    test_runner_router.router,
]:
    app.include_router(_router, dependencies=[Depends(verify_api_key)])

# Mount static files for dashboard
DASHBOARD_DIR = Path(__file__).parent / "Dashboard"
app.mount("/dashboard/css", StaticFiles(directory=DASHBOARD_DIR / "css"), name="css")
app.mount("/dashboard/js", StaticFiles(directory=DASHBOARD_DIR / "js"), name="js")


@app.get("/", tags=["System"])
async def root():
    return {"message": "CoinSwarm API is running", "status": "active"}


@app.get("/dashboard", tags=["Dashboard"])
async def dashboard():
    """Serve the main dashboard."""
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/dashboard/", tags=["Dashboard"])
async def dashboard_slash():
    """Serve the main dashboard (with trailing slash)."""
    return FileResponse(DASHBOARD_DIR / "index.html")


@app.get("/dashboard/evolution", tags=["Dashboard"])
async def evolution_dashboard():
    """Serve the evolution progress dashboard."""
    return FileResponse(DASHBOARD_DIR / "evolution.html")
