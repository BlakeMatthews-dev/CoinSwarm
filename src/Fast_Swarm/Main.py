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
from datetime import UTC, timedelta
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
    Poll REST API for recent candles when WebSocket is not delivering data.

    Binance US WebSocket accepts subscriptions but delivers no data (as of
    2026-05). This loop fetches the latest 1m candles via REST every 60s
    and writes them to enhanced_candles so paper trading always has fresh data.
    """
    import logging
    import time as _time

    logger = logging.getLogger(__name__)
    logger.info("[CandlePoll] Starting REST candle polling loop...")

    await asyncio.sleep(60)

    while True:
        try:
            from Fast_Swarm.Infrastructure.Services.backfill_service import (
                BackfillService,
                BackfillTask,
                BackfillPriority,
            )
            from Fast_Swarm.Database import async_session_maker

            svc = BackfillService()

            symbols_to_poll = ["BTC", "ETH", "SOL"]

            async with async_session_maker() as poll_session:
                from sqlalchemy import text as _text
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
                for tf in ["1m", "5m", "15m", "1h"]:
                    tf_ms = {"1m": 60000, "5m": 300000, "15m": 900000, "1h": 3600000}
                    lookback = max(10, 2) * tf_ms[tf]  # last 10 candles
                    task = BackfillTask(
                        symbol=sym,
                        timeframe=tf,
                        exchange="binance",
                        start_ts=now_ms - lookback,
                        end_ts=now_ms,
                        priority=BackfillPriority.CRITICAL,
                    )
                    try:
                        candles = await svc.fetch_ohlcv(task)
                        if candles:
                            inserted, _ = await svc.store_candles_batch(candles)
                            if inserted > 0:
                                logger.debug("[CandlePoll] %s %s: +%d", sym, tf, inserted)
                    except Exception:
                        pass

        except Exception as e:
            logger.error("[CandlePoll] Loop error: %s", e)

        await asyncio.sleep(60)

    while True:
        try:
            from Fast_Swarm.Infrastructure.Services.backfill_service import BackfillService
            from Fast_Swarm.Database import async_session_maker

            svc = BackfillService()

            symbols_to_poll = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

            async with async_session_maker() as session:
                result = await session.execute(
                    text("""
                        SELECT DISTINCT symbols FROM paper_trading_sessions
                        WHERE status = 'active'
                    """)
                )
                for row in result.fetchall():
                    for s in row[0] if isinstance(row[0], list) else []:
                        base = s.replace("-USDT", "").replace("-USD", "").replace("USDT", "")
                        ccxt_sym = f"{base}USDT" if base != s else s
                        if ccxt_sym not in symbols_to_poll:
                            symbols_to_poll.append(ccxt_sym)

            for sym in symbols_to_poll:
                try:
                    candles = await svc.fetch_ohlcv(
                        type("T", (), {"symbol": sym, "timeframe": "1m", "exchange": "binance"})()
                    )
                    if candles:
                        inserted, _ = await svc.store_candles_batch(candles)
                        if inserted > 0:
                            logger.debug("[CandlePoll] %s 1m: +%d candles", sym, inserted)
                except Exception:
                    pass

            for sym in symbols_to_poll:
                for tf in ["5m", "15m", "1h"]:
                    try:
                        candles = await svc.fetch_ohlcv(
                            type("T", (), {"symbol": sym, "timeframe": tf, "exchange": "binance"})()
                        )
                        if candles:
                            await svc.store_candles_batch(candles)
                    except Exception:
                        pass

        except Exception as e:
            logger.error("[CandlePoll] Loop error: %s", e)

        await asyncio.sleep(60)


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

    # Wait for system to stabilize
    await asyncio.sleep(30)

    # Restore sessions from DB (survives container restarts)
    try:
        restore_session = async_session_maker()
        try:
            restored = await paper_trading_service.restore_sessions(restore_session)
            if restored:
                logger.info("[Paper Trading] Restored %d sessions from DB", restored)
        finally:
            await restore_session.close()
    except Exception as e:
        logger.error("[Paper Trading] Session restore failed: %s", e)

    while True:
        try:
            session = async_session_maker()
            try:
                # Get all active paper trading agents
                active_agents = paper_trading_service.get_all_active_agents()
                logger.info(f"[Paper Trading] Cycle: {len(active_agents)} active agents")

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

                            # Determine regime (from candle or current market)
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
            finally:
                await session.close()

        except Exception as e:
            logger.error(f"[Paper Trading] Loop error: {e}")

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
    from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

    logger = logging.getLogger(__name__)
    logger.info("[LiveTrading] Starting background live trading loop...")

    await asyncio.sleep(35)

    live_service = AgentLiveTradingService()
    await live_service.initialize()

    while True:
        try:
            session = async_session_maker()
            try:
                active_live_agents = await live_service.get_all_active_agents(session)
                logger.info(f"[LiveTrading] Cycle: {len(active_live_agents)} active live agents")

                if not active_live_agents:
                    await asyncio.sleep(15)
                    continue

                all_symbols = set()
                for info in active_live_agents:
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

                            try:
                                from Fast_Swarm.Infrastructure.Services.bear_protection_service import (
                                    BearProtectionService,
                                )

                                bp_service = BearProtectionService()
                                enriched_for_bp = {}
                                for tf in ["1m", "5m", "15m", "1h", "4h"]:
                                    tf_c = await get_latest_enriched_candle(session, symbol, timeframe=tf)
                                    if tf_c:
                                        enriched_for_bp[tf] = tf_c
                                if enriched_for_bp:
                                    defensive = await bp_service.evaluate(symbol, enriched_for_bp)
                                    candle["defensive_trigger"] = 1 if defensive.get("regime") == "DEFENSIVE" else 0
                                    candle["regime"] = defensive.get("regime", "NEUTRAL")
                            except Exception as bp_err:
                                logger.debug(f"[LiveTrading] Bear protection eval failed for {symbol}: {bp_err}")

                            candle_cache[symbol] = candle
                    except Exception as e:
                        logger.error(f"[LiveTrading] Failed to fetch {symbol}: {e}")

                for agent_info in active_live_agents:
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

                            await live_service.evaluate_and_execute(
                                agent_id=agent_id,
                                candle_data=candle,
                            )

                        except Exception as e:
                            try:
                                await session.rollback()
                            except Exception:
                                pass
                            logger.error(f"[LiveTrading] Error for {agent_id[:8]}/{symbol}: {e}")
            finally:
                await session.close()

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

    # 7.6. REST candle polling (fallback for dead Binance US WebSocket)
    print("[Startup] Starting REST candle polling loop...")
    background_tasks.append(asyncio.create_task(candle_poll_loop()))

    # 8.5. Restore live trading sessions from DB
    try:
        from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

        live_restore_service = AgentLiveTradingService()
        await live_restore_service.initialize()
        restored = await live_restore_service.restore_live_sessions()
        print(f"[LiveTrading] Restored {restored} live sessions, syncing positions...")
        await live_restore_service.sync_all_positions()
    except Exception as e:
        print(f"[WARN] Live trading restore failed (may be no active sessions): {e}")

    LIVE_TRADING_ENABLED = os.getenv("LIVE_TRADING_ENABLED", "0") == "1"
    if LIVE_TRADING_ENABLED:
        background_tasks.append(asyncio.create_task(live_trading_loop()))
        print("[LiveTrading] Live trading loop started")
    else:
        print("[LiveTrading] Live trading disabled (LIVE_TRADING_ENABLED != 1)")

    # 9. Start Sentiment Collector (Fear & Greed backfill + 4h refresh)
    print("[Startup] Starting sentiment collector...")
    from Fast_Swarm.Infrastructure.Services.sentiment_collector import sentiment_collector_loop

    background_tasks.append(asyncio.create_task(sentiment_collector_loop()))

    # 10. Start Hivemind Scheduler (coopetition loop -- gated behind HIVEMIND_ENABLED=true)
    print(f"[Startup] Starting hivemind scheduler (HIVEMIND_ENABLED={os.getenv('HIVEMIND_ENABLED', 'false')})...")
    from Fast_Swarm.Agents.Hivemind.Services.hivemind_scheduler_service import hivemind_scheduler_loop

    background_tasks.append(asyncio.create_task(hivemind_scheduler_loop()))

    # 11. Emergency shutdown: trigger global kill switch on SIGTERM/SIGINT
    def _emergency_shutdown(signum, frame):
        print(f"[EMERGENCY] Signal {signum} received, triggering global kill switch...")
        # RISK-2: raise the sync halt flag immediately in the signal handler
        # (no event loop needed — threading.Event.set() is always safe here).
        from Fast_Swarm.Trading.halt_state import set_halted

        set_halted("sigterm")
        asyncio.create_task(_trigger_kill_switch())

    async def _trigger_kill_switch():
        try:
            from Fast_Swarm.Trading.Routers.trading_router import trigger_global_kill_switch

            await trigger_global_kill_switch()
        except Exception as e:
            print(f"[EMERGENCY] Kill switch failed: {e}")

    signal.signal(signal.SIGTERM, _emergency_shutdown)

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
    allow_origins=["*"],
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
