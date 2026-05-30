# Windows + psycopg3 fix: MUST be before any asyncio imports
import sys

if sys.platform == "win32":
    import asyncio

    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os
import logging
from contextlib import contextmanager

from dotenv import load_dotenv
from sqlalchemy import create_engine, event, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlmodel import SQLModel
from sqlmodel.ext.asyncio.session import AsyncSession

load_dotenv()

_log = logging.getLogger(__name__)

POSTGRES_USER = os.getenv("POSTGRES_USER", "coinswarm")
POSTGRES_DB = os.getenv("POSTGRES_DB", "coinswarm")
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = os.getenv("POSTGRES_PORT", "5432")

_is_test = "test" in POSTGRES_DB.lower()
_pw_env = os.getenv("POSTGRES_PASSWORD")
if _pw_env:
    POSTGRES_PASSWORD = _pw_env
elif _is_test:
    POSTGRES_PASSWORD = "coinswarm_dev_2024"
else:
    raise RuntimeError(
        "POSTGRES_PASSWORD env var is required (not running tests). "
        "Set POSTGRES_PASSWORD or set POSTGRES_DB to a name containing 'test'."
    )

# psycopg3 connection URLs (unified driver for both async and sync)
# psycopg3 has native async support, replacing the need for asyncpg + psycopg2
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    f"postgresql+psycopg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
)

# Sync URL uses the same psycopg driver (psycopg3 supports both modes)
SYNC_DATABASE_URL = os.getenv(
    "SYNC_DATABASE_URL",
    f"postgresql+psycopg://{POSTGRES_USER}:{POSTGRES_PASSWORD}@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
)
# SYNC_DATABASE_URL is needed by scripts/ (e.g., delete_unresolvable_patterns.py)
# and test suite (Tests/Unit/Infrastructure/test_database.py). Same driver as
# async (psycopg3), differing only in engine type (sync vs async).

# Lazy engine initialization - created on first use, not at import time
# This ensures the event loop policy is set before engine creation
_engine = None
_sync_engine = None
_async_session_maker = None
_sync_session_maker = None


def get_async_engine():
    """Get async engine (created lazily to respect event loop policy)."""
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            DATABASE_URL,
            echo=False,
            future=True,
            pool_size=40,
            max_overflow=60,
            pool_pre_ping=True,
            pool_recycle=1800,
            pool_timeout=30,
            # DR 2026-04-06: hard server-side limits to prevent the bulk-fitness
            # UPDATE from holding a connection indefinitely and being killed by
            # the OS/bridge. statement_timeout caps any single statement; the
            # idle-in-transaction guard cuts orphaned transactions.
            connect_args={
                # statement_timeout=60s caps any single SQL statement so a runaway
                # query (e.g., the original 79-row JSONB UPDATE that crashed the
                # orchestrator on 2026-04-02) cannot hold a connection forever.
                #
                # idle_in_transaction_session_timeout was 120s but that tripped
                # the orchestrator's pattern-test phase: it holds one shared
                # session across many pattern tests, and the inter-test pauses
                # exceeded 2 min, which caused trade persistence to fail with
                # "consuming input failed: server closed the connection
                # unexpectedly" on every other pattern. Bumped to 10 min.
                "options": "-c statement_timeout=60000 -c idle_in_transaction_session_timeout=600000",
            },
        )
        _register_disconnect_events(_engine)
    return _engine


def _register_disconnect_events(eng):
    """Teach SQLAlchemy's pool to treat idle-in-transaction kills as disconnects.

    pool_pre_ping sends SELECT 1 before returning pooled connections; it discards
    a connection only when is_disconnect() returns True for the error. psycopg3
    doesn't classify IdleInTransactionSessionTimeout (25P03) as a disconnect by
    default, so a killed connection leaks into the pool and the next session that
    checks it out gets the buffered error on its very first query.

    handle_error fires for every SQL exception, including pre-ping failures. Setting
    context.is_disconnect = True here instructs the pool to invalidate the connection.
    """
    @event.listens_for(eng.sync_engine, "handle_error")
    def _handle_error(context):
        exc = context.original_exception
        pgcode = getattr(exc, "pgcode", None)
        if pgcode is None:
            cause = getattr(exc, "__cause__", None)
            pgcode = getattr(cause, "pgcode", None)
        # 25P03 = idle_in_transaction_session_timeout
        # 57P01 = admin_shutdown  57P02 = crash_shutdown  57014 = query_canceled
        if pgcode in ("25P03", "57P01", "57P02"):
            context.is_disconnect = True


def get_sync_engine_instance():
    """Get sync engine (created lazily)."""
    global _sync_engine
    if _sync_engine is None:
        _sync_engine = create_engine(
            SYNC_DATABASE_URL,
            echo=False,
            future=True,
            pool_size=40,
            max_overflow=50,
            pool_pre_ping=True,
            pool_recycle=1800,
            pool_timeout=30,
        )
    return _sync_engine


def async_session_maker():
    """Create and return a new AsyncSession instance (NOT a session factory).

    Despite the name, this returns a session, not a sessionmaker. Used
    throughout the codebase as ``async with async_session_maker() as session``.
    """
    global _async_session_maker
    if _async_session_maker is None:
        _async_session_maker = sessionmaker(get_async_engine(), class_=AsyncSession, expire_on_commit=False)
    return _async_session_maker()


async def create_session():
    """Create a new async session. Preferred over async_session_maker for clarity."""
    return async_session_maker()


def sync_session_maker():
    """Get sync session maker (created lazily)."""
    global _sync_session_maker
    if _sync_session_maker is None:
        _sync_session_maker = sessionmaker(get_sync_engine_instance(), class_=Session, expire_on_commit=False)
    return _sync_session_maker()


@contextmanager
def get_sync_session():
    """Get a sync database session (for local_agents code)."""
    session = sync_session_maker()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


async def get_session():
    """
    FastAPI dependency for async database sessions.

    Creates a new session per request, properly handles cleanup.
    Uses explicit session creation to avoid async generator race conditions.
    """
    session = async_session_maker()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


def get_engine() -> AsyncEngine:
    return get_async_engine()


async def ensure_migration_table(engine):
    async with engine.begin() as conn:
        await conn.execute(
            text("""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version VARCHAR(20) PRIMARY KEY,
                applied_at TIMESTAMPTZ DEFAULT NOW()
            )
        """)
        )


async def is_migration_applied(version: str, engine) -> bool:
    async with engine.begin() as conn:
        result = await conn.execute(text("SELECT 1 FROM schema_migrations WHERE version = :v"), {"v": version})
        return result.fetchone() is not None


async def record_migration(version: str, engine):
    async with engine.begin() as conn:
        await conn.execute(
            text("INSERT INTO schema_migrations (version) VALUES (:v) ON CONFLICT DO NOTHING"), {"v": version}
        )


async def init_db():
    # Import all SQLModel table definitions so they register with
    # SQLModel.metadata before create_all runs. Models without a service
    # consumer at import-time (e.g. live_roster_models) must be imported here
    # explicitly.
    from Fast_Swarm.Trading.Models import live_roster_models  # noqa: F401

    engine = get_async_engine()
    await ensure_migration_table(engine)

    # Clear any idle-in-transaction sessions that would block ALTER TABLE
    # migrations on enhanced_candles (which need ACCESS EXCLUSIVE lock).
    # These are left by background tasks that ran SELECT queries but never
    # committed, typically from a previous startup that was interrupted.
    async with engine.begin() as conn:
        await conn.execute(text("""
            SELECT pg_terminate_backend(pid)
            FROM pg_stat_activity
            WHERE datname = current_database()
              AND state = 'idle in transaction'
              AND pid != pg_backend_pid()
              AND (query ILIKE '%enhanced_candles%' OR query = '')
        """))

    async with engine.begin() as conn:
        # await conn.run_sync(SQLModel.metadata.drop_all)
        await conn.run_sync(SQLModel.metadata.create_all)

        # Run schema migrations for existing tables that may be missing columns
        await _run_migrations(conn)


async def _run_migrations(conn):
    """
    Add missing columns to existing tables.
    SQLModel.metadata.create_all doesn't alter existing tables.

    Data migrations are versioned via the schema_migrations table.
    DDL migrations use IF NOT EXISTS / DO $$ guards for idempotency.
    """
    from sqlalchemy import text

    import logging
    _log = logging.getLogger(__name__)
    engine = conn.get_engine() if hasattr(conn, 'get_engine') else None

    async def _is_applied(version: str) -> bool:
        if engine is None:
            return False
        try:
            r = await conn.execute(
                text("SELECT 1 FROM schema_migrations WHERE version = :v"),
                {"v": version},
            )
            return r.fetchone() is not None
        except Exception:
            return False

    async def _record(version: str):
        if engine is None:
            return
        try:
            await conn.execute(
                text("INSERT INTO schema_migrations (version) VALUES (:v) ON CONFLICT DO NOTHING"),
                {"v": version},
            )
        except Exception:
            pass

    # Migration: Add missing columns to candles table
    await conn.execute(
        text("""
        DO $$
        BEGIN
            -- Add exchange column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'candles' AND column_name = 'exchange'
            ) THEN
                ALTER TABLE candles ADD COLUMN exchange VARCHAR DEFAULT 'binance';
                CREATE INDEX IF NOT EXISTS ix_candles_exchange ON candles(exchange);
            END IF;

            -- Add quote_volume column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'candles' AND column_name = 'quote_volume'
            ) THEN
                ALTER TABLE candles ADD COLUMN quote_volume FLOAT DEFAULT NULL;
            END IF;

            -- Add is_closed column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'candles' AND column_name = 'is_closed'
            ) THEN
                ALTER TABLE candles ADD COLUMN is_closed BOOLEAN DEFAULT TRUE;
            END IF;
        END $$;
    """)
    )

    # DR 2026-04-08 task #38 -- candles.timestamp unit migration.
    # (versioned: only runs once)
    if not await _is_applied("20260408_timestamp_ms"):
        #
        # Historical writers were inconsistent: handle_live_kline wrote
        # milliseconds (binance native format), _finalize_minute_candle wrote
        # seconds (because it did `(ts_ms // 60000) * 60` instead of `* 60000`).
        # Result: coinbase candles (tick-only path) were all in seconds, binance
        # was split between both units. Most downstream readers do
        # `datetime.fromtimestamp(timestamp / 1000, ...)` -- silently broken for
        # the seconds-encoded rows, which placed every coinbase candle in 1970.
        #
        # The collector fix is in collector_service.py (handle_live_trade and
        # _aggregate_to_higher_timeframes). This migration brings legacy seconds
        # rows up to ms by multiplying by 1000.
        #
        # Cutoff at 1e11: in seconds that's year 5138, in ms it's year 1973.
        # Anything below 1e11 is unambiguously in seconds; anything above is
        # unambiguously in ms.
        await conn.execute(
            text("""
            UPDATE candles
            SET timestamp = timestamp * 1000
            WHERE timestamp IS NOT NULL AND timestamp < 100000000000;
            """)
        )
        await _record("20260408_timestamp_ms")
        _log.info("[DB] Migration 20260408_timestamp_ms applied")

    # Belt-and-suspenders: a CHECK constraint so any future writer that
    # produces seconds-encoded values is rejected at insert time instead of
    # silently corrupting downstream readers. Add only if not already present.
    await conn.execute(
        text("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_constraint
                WHERE conname = 'candles_timestamp_is_ms'
            ) THEN
                ALTER TABLE candles
                ADD CONSTRAINT candles_timestamp_is_ms
                CHECK (timestamp IS NULL OR timestamp >= 100000000000);
            END IF;
        END $$;
    """)
    )

    # Migration: Add 'exchange' column to tickers table if missing
    await conn.execute(
        text("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'tickers' AND column_name = 'exchange'
            ) THEN
                ALTER TABLE tickers ADD COLUMN exchange VARCHAR DEFAULT 'binance';
                CREATE INDEX IF NOT EXISTS ix_tickers_exchange ON tickers(exchange);
            END IF;
        END $$;
    """)
    )

    # Migration: Add performance metric columns to agents table if missing
    await conn.execute(
        text("""
        DO $$
        BEGIN
            -- Add sharpe_ratio column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'sharpe_ratio'
            ) THEN
                ALTER TABLE agents ADD COLUMN sharpe_ratio FLOAT DEFAULT NULL;
            END IF;

            -- Add sortino_ratio column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'sortino_ratio'
            ) THEN
                ALTER TABLE agents ADD COLUMN sortino_ratio FLOAT DEFAULT NULL;
            END IF;

            -- Add calmar_ratio column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'calmar_ratio'
            ) THEN
                ALTER TABLE agents ADD COLUMN calmar_ratio FLOAT DEFAULT NULL;
            END IF;

            -- Add max_drawdown_pct column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'max_drawdown_pct'
            ) THEN
                ALTER TABLE agents ADD COLUMN max_drawdown_pct FLOAT DEFAULT 0.0;
            END IF;

            -- Add annualized_roi_pct column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'annualized_roi_pct'
            ) THEN
                ALTER TABLE agents ADD COLUMN annualized_roi_pct FLOAT DEFAULT 0.0;
            END IF;

            -- Add last_backtest_at column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'last_backtest_at'
            ) THEN
                ALTER TABLE agents ADD COLUMN last_backtest_at TIMESTAMP DEFAULT NULL;
            END IF;
        END $$;
    """)
    )

    # Migration: Add is_active column to patterns table if missing
    await conn.execute(
        text("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'patterns' AND column_name = 'is_active'
            ) THEN
                ALTER TABLE patterns ADD COLUMN is_active BOOLEAN DEFAULT TRUE;
                CREATE INDEX IF NOT EXISTS ix_patterns_is_active ON patterns(is_active);
            END IF;
        END $$;
    """)
    )

    # Migration: Add missing columns to agents table (model/DB mismatch)
    await conn.execute(
        text("""
        DO $$
        BEGIN
            -- Add level column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'level'
            ) THEN
                ALTER TABLE agents ADD COLUMN level INTEGER DEFAULT 1;
            END IF;

            -- Add spawn_count_since_level column (resets at every 5-spawn milestone)
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'spawn_count_since_level'
            ) THEN
                ALTER TABLE agents ADD COLUMN spawn_count_since_level INTEGER NOT NULL DEFAULT 0;
            END IF;

            -- Add status column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'status'
            ) THEN
                ALTER TABLE agents ADD COLUMN status VARCHAR DEFAULT 'active';
            END IF;

            -- Add pattern_weights column (JSONB)
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'pattern_weights'
            ) THEN
                ALTER TABLE agents ADD COLUMN pattern_weights JSONB DEFAULT '{}';
            END IF;

            -- Add parent_a_id column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'parent_a_id'
            ) THEN
                ALTER TABLE agents ADD COLUMN parent_a_id VARCHAR DEFAULT NULL;
            END IF;

            -- Add parent_b_id column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'parent_b_id'
            ) THEN
                ALTER TABLE agents ADD COLUMN parent_b_id VARCHAR DEFAULT NULL;
            END IF;

            -- Add trading_philosophy column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'trading_philosophy'
            ) THEN
                ALTER TABLE agents ADD COLUMN trading_philosophy TEXT DEFAULT NULL;
            END IF;

            -- Add backtest_count column (model uses this name)
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'agents' AND column_name = 'backtest_count'
            ) THEN
                ALTER TABLE agents ADD COLUMN backtest_count INTEGER DEFAULT 0;
            END IF;
        END $$;
    """)
    )

    # Migration: Add agent-specific columns to backtest_trades_unified if missing
    # The table itself is created by 001_unified_trades.sql migration
    await conn.execute(
        text("""
        DO $$
        BEGIN
            -- Add agent_id column for agent backtest tracking
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'backtest_trades_unified' AND column_name = 'agent_id'
            ) THEN
                ALTER TABLE backtest_trades_unified ADD COLUMN agent_id TEXT;
                CREATE INDEX IF NOT EXISTS idx_backtest_trades_agent ON backtest_trades_unified(agent_id);
            END IF;

            -- Add decision zone columns for AI tracking
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'backtest_trades_unified' AND column_name = 'entry_confidence'
            ) THEN
                ALTER TABLE backtest_trades_unified ADD COLUMN entry_confidence FLOAT;
            END IF;

            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'backtest_trades_unified' AND column_name = 'decision_zone'
            ) THEN
                ALTER TABLE backtest_trades_unified ADD COLUMN decision_zone TEXT;
            END IF;

            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'backtest_trades_unified' AND column_name = 'ai_consulted'
            ) THEN
                ALTER TABLE backtest_trades_unified ADD COLUMN ai_consulted BOOLEAN DEFAULT FALSE;
            END IF;

            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'backtest_trades_unified' AND column_name = 'ai_decision'
            ) THEN
                ALTER TABLE backtest_trades_unified ADD COLUMN ai_decision TEXT;
            END IF;
        END $$;
    """)
    )

    # Migration: Recreate evolution_cycles table with VARCHAR keys (was UUID)
    # First check if the table has wrong type and drop if needed
    await conn.execute(
        text("""
        DO $$
        BEGIN
            -- Check if cycle_id column is UUID type (wrong) and drop table if so
            IF EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'evolution_cycles'
                AND column_name = 'cycle_id'
                AND data_type = 'uuid'
            ) THEN
                DROP TABLE IF EXISTS evolution_events CASCADE;
                DROP TABLE IF EXISTS evolution_cycles CASCADE;
            END IF;
        END $$
    """)
    )

    await conn.execute(
        text("""
        CREATE TABLE IF NOT EXISTS evolution_cycles (
            cycle_id VARCHAR PRIMARY KEY,
            cycle_number INTEGER NOT NULL,
            phase VARCHAR NOT NULL,
            started_at TIMESTAMPTZ NOT NULL,
            completed_at TIMESTAMPTZ,
            duration_seconds INTEGER,
            agents_at_start INTEGER,
            agents_spawned INTEGER DEFAULT 0,
            agents_culled INTEGER DEFAULT 0,
            agents_reproduced INTEGER DEFAULT 0,
            top_elo FLOAT,
            avg_elo FLOAT,
            status VARCHAR NOT NULL,
            error_message TEXT,
            config JSONB DEFAULT '{}'
        )
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_evolution_cycles_status ON evolution_cycles(status)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_evolution_cycles_started ON evolution_cycles(started_at DESC)
    """)
    )

    # Migration: Create evolution_events table for detailed tracking
    await conn.execute(
        text("""
        CREATE TABLE IF NOT EXISTS evolution_events (
            event_id VARCHAR PRIMARY KEY,
            cycle_id VARCHAR REFERENCES evolution_cycles(cycle_id),
            event_type VARCHAR NOT NULL,
            entity_type VARCHAR NOT NULL,
            entity_id VARCHAR NOT NULL,
            data JSONB DEFAULT '{}',
            occurred_at TIMESTAMPTZ NOT NULL
        )
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_evolution_events_cycle ON evolution_events(cycle_id)
    """)
    )

    # Migration: Add missing columns to exchange_state table
    await conn.execute(
        text("""
        DO $$
        BEGIN
            -- Add latency_ms column
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'exchange_state' AND column_name = 'latency_ms'
            ) THEN
                ALTER TABLE exchange_state ADD COLUMN latency_ms FLOAT DEFAULT NULL;
            END IF;
        END $$;
    """)
    )

    # Migration: Create system_config table for runtime configuration
    await conn.execute(
        text("""
        CREATE TABLE IF NOT EXISTS system_config (
            key VARCHAR(100) PRIMARY KEY,
            value JSONB NOT NULL,
            source VARCHAR(20) DEFAULT 'yaml',
            updated_at TIMESTAMPTZ DEFAULT NOW()
        )
    """)
    )

    # Migration: Genesis indexes for evolutionary index strategy
    # Agents table indexes
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_agents_status ON agents(status)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_agents_fitness ON agents(fitness_score DESC)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_agents_status_fitness ON agents(status, fitness_score DESC)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_agents_generation ON agents(generation)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_agents_generation_status ON agents(generation, status)
    """)
    )

    # Patterns table indexes
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_patterns_status ON patterns(status)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_patterns_fitness ON patterns(fitness_score DESC)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_patterns_origin ON patterns(origin)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_patterns_symbol ON patterns(symbol)
    """)
    )

    # Backtest trades table indexes
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_backtest_trades_symbol ON backtest_trades_unified(symbol)
    """)
    )
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_backtest_trades_winner ON backtest_trades_unified(is_winner)
    """)
    )

    # Enhanced candles unique constraint (required for ON CONFLICT in backfill)
    # Try to create index - if duplicates exist, log warning and continue
    try:
        await conn.execute(
            text("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_enhanced_candles_unique
            ON enhanced_candles(symbol, timeframe, time)
        """)
        )
        print("[DB] Enhanced candles unique index ready")
    except Exception as e:
        if "duplicate key" in str(e).lower():
            print("[DB] WARNING: Duplicates exist in enhanced_candles - run dedupe script manually")
            print("[DB] Backfill ON CONFLICT will fail until duplicates are removed")
        else:
            print(f"[DB] Index creation error: {e}")

    # Performance indexes for candle lookups (10-50x faster queries)
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_enhanced_candles_symbol_tf_time
        ON enhanced_candles(symbol, timeframe, time DESC)
    """)
    )

    # Agent backtest window detection index
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_backtest_trades_agent_window
        ON backtest_trades_unified(agent_id, symbol, timeframe, entry_timestamp)
        """)
    )

    # Regime index for backtest trades (NEW for regime tracking)
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_backtest_trades_regime
        ON backtest_trades_unified(regime)
        """)
    )

    # GIN index for JSONB pattern queries on agents
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_agents_assigned_patterns_gin
        ON agents USING GIN(assigned_patterns)
    """)
    )

    # Composite index for pattern priority queue (discovery service)
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_patterns_priority_backtest
        ON patterns(is_active, priority DESC NULLS LAST, last_backtest_at ASC NULLS FIRST)
    """)
    )

    # Composite index for active patterns with fitness (stats service)
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_patterns_active_fitness
        ON patterns(is_active, fitness_score DESC NULLS LAST)
    """)
    )

    # Partial index for active agents only (faster evolution queries)
    await conn.execute(
        text("""
        CREATE INDEX IF NOT EXISTS idx_agents_active_only
        ON agents(fitness_score DESC NULLS LAST) WHERE status = 'active'
    """)
    )

    # Materialized view for fast time range lookups (avoids full table scan)
    await conn.execute(
        text("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM pg_matviews WHERE matviewname = 'asset_timeframe_ranges'
            ) THEN
                CREATE MATERIALIZED VIEW asset_timeframe_ranges AS
                SELECT symbol, timeframe,
                       EXTRACT(EPOCH FROM MIN(time)) * 1000 as min_ts,
                       EXTRACT(EPOCH FROM MAX(time)) * 1000 as max_ts,
                       COUNT(*) as candle_count
                FROM enhanced_candles
                GROUP BY symbol, timeframe;

                CREATE UNIQUE INDEX ON asset_timeframe_ranges(symbol, timeframe);
            END IF;
        END $$
    """)
    )
    print("[DB] Performance indexes created")

    if not await _is_applied("20260523_small_indexes"):
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS idx_enhanced_candles_regime ON enhanced_candles(regime) WHERE regime IS NOT NULL")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS idx_agent_memories_agent_deleted ON agent_memories(agent_id, deleted)")
        )
        await conn.execute(
            text("CREATE INDEX IF NOT EXISTS idx_crucible_entries_status ON crucible_entries(status)")
        )
        await _record("20260523_small_indexes")

    # Per-regime risk metrics column on crucible_entries.
    # Stores {regime: {sortino_ratio, sharpe_ratio, max_drawdown_pct, win_rate,
    # total_roi_pct, profit_factor, expectancy, total_trades}} populated by
    # _aggregate_regime_metrics. Backfill of existing rows is separate work.
    if not await _is_applied("20260525_crucible_regime_metrics"):
        await conn.execute(text("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'crucible_entries' AND column_name = 'regime_metrics'
                ) THEN
                    ALTER TABLE crucible_entries
                        ADD COLUMN regime_metrics JSONB DEFAULT '{}'::jsonb;
                END IF;
            END $$;
        """))
        await _record("20260525_crucible_regime_metrics")

    # Live-roster pipeline: state column on paper_trading_sessions allows the
    # roster sync to mark agents as 'winding_down' (no new entries, exits still
    # run). Default 'active' is backward-compatible with existing behavior.
    if not await _is_applied("20260525_paper_trading_sessions_state"):
        await conn.execute(text("""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_name = 'paper_trading_sessions' AND column_name = 'state'
                ) THEN
                    ALTER TABLE paper_trading_sessions
                        ADD COLUMN state VARCHAR NOT NULL DEFAULT 'active';
                END IF;
            END $$;
        """))
        await _record("20260525_paper_trading_sessions_state")

    # Live-roster pipeline: regular tables (not hypertables) for now. The
    # SQLModel id-as-PK conflicts with TimescaleDB's requirement that the
    # partitioning column be in the primary key. Volume is low (~25 rows per
    # hour) so a regular table works fine. Promote to hypertable later by:
    #   1. Rebuilding the table with composite PK (time + something)
    #   2. Calling create_hypertable in a separate transaction
    # Tracked in backlog. For now, just record the migration as done.
    if not await _is_applied("20260525_live_roster_hypertables"):
        await _record("20260525_live_roster_hypertables")

    # Migration: Fix stale pattern fitness values (versioned)
    # Patterns with non-zero fitness but 0 trades/ROI/win_rate are stale - reset to NULL
    if not await _is_applied("20260526_bear_protection_state"):
        await conn.execute(
            text("""
                CREATE TABLE IF NOT EXISTS bear_protection_state (
                    scope        TEXT PRIMARY KEY,
                    regime       TEXT NOT NULL DEFAULT 'NEUTRAL',
                    regime_since TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    raw_regime   TEXT NOT NULL DEFAULT 'NEUTRAL',
                    triggered_by TEXT,
                    updated_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
            """)
        )
        await conn.execute(
            text("""
                INSERT INTO bear_protection_state
                    (scope, regime, regime_since, raw_regime, triggered_by, updated_at)
                VALUES
                    ('global', 'NEUTRAL', NOW(), 'NEUTRAL', 'startup', NOW())
                ON CONFLICT (scope) DO NOTHING
            """)
        )
        _log.info("[DB] bear_protection_state table created and seeded")
        await _record("20260526_bear_protection_state")

    if not await _is_applied("20260511_stale_fitness_reset"):
        result = await conn.execute(
            text("""
                UPDATE patterns
                SET fitness_score = NULL
                WHERE fitness_score IS NOT NULL
                  AND fitness_score > 0
                  AND (total_trades IS NULL OR total_trades = 0)
                  AND (total_roi_pct IS NULL OR total_roi_pct = 0)
                  AND (win_rate IS NULL OR win_rate = 0)
                RETURNING pattern_id
            """)
        )
        rows = result.fetchall()
        if rows:
            _log.info("[DB] Fixed %d patterns with stale fitness values (reset to NULL)", len(rows))
        await _record("20260511_stale_fitness_reset")

    # Migration: Add derived/computed indicator columns to enhanced_candles
    # These are precomputed for fast pattern matching (previously computed on-the-fly)
    await conn.execute(
        text("""
        DO $$
        BEGIN
            -- MA Cross signals
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'ma_cross_20_50') THEN
                ALTER TABLE enhanced_candles ADD COLUMN ma_cross_20_50 INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'golden_cross') THEN
                ALTER TABLE enhanced_candles ADD COLUMN golden_cross INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'death_cross') THEN
                ALTER TABLE enhanced_candles ADD COLUMN death_cross INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'macd_cross') THEN
                ALTER TABLE enhanced_candles ADD COLUMN macd_cross INTEGER;
            END IF;

            -- Price vs MA percentages
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_vs_ema_9_pct') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_vs_ema_9_pct DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_vs_ema_20_pct') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_vs_ema_20_pct DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_vs_ema_21_pct') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_vs_ema_21_pct DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_vs_sma_50_pct') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_vs_sma_50_pct DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_vs_sma_200_pct') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_vs_sma_200_pct DOUBLE PRECISION;
            END IF;

            -- Price above MA booleans
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_above_ema_9') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_above_ema_9 INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_above_ema_20') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_above_ema_20 INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_above_ema_21') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_above_ema_21 INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_above_sma_50') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_above_sma_50 INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_above_sma_200') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_above_sma_200 INTEGER;
            END IF;

            -- RSI conditions
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'rsi_oversold') THEN
                ALTER TABLE enhanced_candles ADD COLUMN rsi_oversold INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'rsi_overbought') THEN
                ALTER TABLE enhanced_candles ADD COLUMN rsi_overbought INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'rsi_neutral') THEN
                ALTER TABLE enhanced_candles ADD COLUMN rsi_neutral INTEGER;
            END IF;

            -- Stochastic conditions
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'stoch_oversold') THEN
                ALTER TABLE enhanced_candles ADD COLUMN stoch_oversold INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'stoch_overbought') THEN
                ALTER TABLE enhanced_candles ADD COLUMN stoch_overbought INTEGER;
            END IF;

            -- Trend conditions
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'strong_trend') THEN
                ALTER TABLE enhanced_candles ADD COLUMN strong_trend INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'weak_trend') THEN
                ALTER TABLE enhanced_candles ADD COLUMN weak_trend INTEGER;
            END IF;

            -- Regime indicators
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'volatility_regime') THEN
                ALTER TABLE enhanced_candles ADD COLUMN volatility_regime VARCHAR(20);
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'trend_regime') THEN
                ALTER TABLE enhanced_candles ADD COLUMN trend_regime VARCHAR(20);
            END IF;

            -- Session indicators
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'is_asian_session') THEN
                ALTER TABLE enhanced_candles ADD COLUMN is_asian_session INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'is_london_session') THEN
                ALTER TABLE enhanced_candles ADD COLUMN is_london_session INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'is_us_session') THEN
                ALTER TABLE enhanced_candles ADD COLUMN is_us_session INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'is_us_market_hours') THEN
                ALTER TABLE enhanced_candles ADD COLUMN is_us_market_hours INTEGER;
            END IF;

            -- Bollinger conditions
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_at_bb_upper') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_at_bb_upper INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'price_at_bb_lower') THEN
                ALTER TABLE enhanced_candles ADD COLUMN price_at_bb_lower INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'bb_squeeze') THEN
                ALTER TABLE enhanced_candles ADD COLUMN bb_squeeze INTEGER;
            END IF;

            -- Volume conditions
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'high_volume') THEN
                ALTER TABLE enhanced_candles ADD COLUMN high_volume INTEGER;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'low_volume') THEN
                ALTER TABLE enhanced_candles ADD COLUMN low_volume INTEGER;
            END IF;

            -- Metadata
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'derived_computed_at') THEN
                ALTER TABLE enhanced_candles ADD COLUMN derived_computed_at TIMESTAMPTZ;
            END IF;

            -- Motion derivatives (Bear Protection)
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'close_velocity_zscore') THEN
                ALTER TABLE enhanced_candles ADD COLUMN close_velocity_zscore DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'close_acceleration_zscore') THEN
                ALTER TABLE enhanced_candles ADD COLUMN close_acceleration_zscore DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'close_jerk_zscore') THEN
                ALTER TABLE enhanced_candles ADD COLUMN close_jerk_zscore DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'adx_14_velocity_zscore') THEN
                ALTER TABLE enhanced_candles ADD COLUMN adx_14_velocity_zscore DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'adx_14_acceleration_zscore') THEN
                ALTER TABLE enhanced_candles ADD COLUMN adx_14_acceleration_zscore DOUBLE PRECISION;
            END IF;
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'adx_14_jerk_zscore') THEN
                ALTER TABLE enhanced_candles ADD COLUMN adx_14_jerk_zscore DOUBLE PRECISION;
            END IF;

            -- CTC trigger
            IF NOT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name = 'enhanced_candles' AND column_name = 'defensive_trigger') THEN
                ALTER TABLE enhanced_candles ADD COLUMN defensive_trigger INTEGER;
            END IF;
        END $$;
    """)
    )
    print("[DB] Derived indicator columns added to enhanced_candles")

    # Migration: backtest_runs tables - record every (entity, window) test with metrics
    await conn.execute(
        text("""
        CREATE TABLE IF NOT EXISTS pattern_backtest_runs (
            id SERIAL PRIMARY KEY,
            pattern_id VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            timeframe VARCHAR NOT NULL,
            start_ts BIGINT NOT NULL,
            end_ts BIGINT NOT NULL,
            regime VARCHAR,
            source VARCHAR,
            total_trades INT DEFAULT 0,
            winning_trades INT DEFAULT 0,
            win_rate FLOAT,
            total_pnl_pct FLOAT,
            max_drawdown_pct FLOAT,
            sharpe_ratio FLOAT,
            sortino_ratio FLOAT,
            calmar_ratio FLOAT,
            profit_factor FLOAT,
            benchmark_return_pct FLOAT,
            alpha_pct FLOAT,
            expectancy_pct FLOAT,
            fitness_score FLOAT,
            duration_days INT,
            status VARCHAR DEFAULT 'completed',
            run_at TIMESTAMPTZ DEFAULT NOW(),
            UNIQUE (pattern_id, symbol, timeframe, start_ts, end_ts)
        )
    """)
    )
    await conn.execute(
        text("""
        CREATE TABLE IF NOT EXISTS agent_backtest_runs (
            id SERIAL PRIMARY KEY,
            agent_id VARCHAR NOT NULL,
            symbol VARCHAR NOT NULL,
            timeframe VARCHAR NOT NULL,
            start_ts BIGINT NOT NULL,
            end_ts BIGINT NOT NULL,
            regime VARCHAR,
            source VARCHAR,
            total_trades INT DEFAULT 0,
            winning_trades INT DEFAULT 0,
            win_rate FLOAT,
            total_pnl_pct FLOAT,
            max_drawdown_pct FLOAT,
            sharpe_ratio FLOAT,
            sortino_ratio FLOAT,
            calmar_ratio FLOAT,
            profit_factor FLOAT,
            benchmark_return_pct FLOAT,
            alpha_pct FLOAT,
            expectancy_pct FLOAT,
            fitness_score FLOAT,
            duration_days INT,
            run_at TIMESTAMPTZ DEFAULT NOW(),
            UNIQUE (agent_id, symbol, timeframe, start_ts, end_ts)
        )
    """)
    )
    await conn.execute(
        text("""
        DO $$
        BEGIN
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'backtest_trades_unified' AND column_name = 'run_id'
            ) THEN
                ALTER TABLE backtest_trades_unified ADD COLUMN run_id INT;
            END IF;
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'backtest_trades_unified' AND column_name = 'run_type'
            ) THEN
                ALTER TABLE backtest_trades_unified ADD COLUMN run_type VARCHAR;
            END IF;
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'live_trades_unified' AND column_name = 'run_id'
            ) THEN
                ALTER TABLE live_trades_unified ADD COLUMN run_id INT;
            END IF;
            IF NOT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_name = 'live_trades_unified' AND column_name = 'run_type'
            ) THEN
                ALTER TABLE live_trades_unified ADD COLUMN run_type VARCHAR;
            END IF;
        END $$;
    """)
    )
    await conn.execute(
        text("CREATE INDEX IF NOT EXISTS idx_pattern_backtest_runs_pattern ON pattern_backtest_runs(pattern_id)")
    )
    await conn.execute(
        text("CREATE INDEX IF NOT EXISTS idx_pattern_backtest_runs_fitness ON pattern_backtest_runs(fitness_score DESC NULLS LAST)")
    )
    await conn.execute(
        text("CREATE INDEX IF NOT EXISTS idx_agent_backtest_runs_agent ON agent_backtest_runs(agent_id)")
    )
    await conn.execute(
        text("CREATE INDEX IF NOT EXISTS idx_agent_backtest_runs_fitness ON agent_backtest_runs(fitness_score DESC NULLS LAST)")
    )
    await conn.execute(
        text("CREATE INDEX IF NOT EXISTS idx_backtest_trades_run ON backtest_trades_unified(run_id) WHERE run_id IS NOT NULL")
    )
    await conn.execute(
        text("CREATE INDEX IF NOT EXISTS idx_live_trades_run ON live_trades_unified(run_id) WHERE run_id IS NOT NULL")
    )
    print("[DB] backtest_runs tables and run_id columns created")
    await conn.execute(
        text("""
        CREATE TABLE IF NOT EXISTS paper_trading_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
    """)
    )
    print("[DB] paper_trading_meta table ready")
