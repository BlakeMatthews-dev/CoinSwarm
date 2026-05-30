"""EDD regression: bear-protection regime fires during the real BTC drawdown.

This is the long-term guard for the whole bear-protection effort. On broken `main`
the DEFENSIVE regime never fired during the 2025->2026 BTC decline (~$94K->~$77K),
which is exactly why agents bled through the bear market. This test steps
RegimeDetectionService.detect(as_of_time=...) across that historical span using REAL
enriched candle data and asserts DEFENSIVE fires a meaningful number of times.

Data dependency: regime detection reads enhanced_candles, which only exist in the live
`coinswarm` database, NOT the `coinswarm_test` DB the normal fixtures use. So this test
builds its own READ-ONLY engine pointed at the data DB (env REPLAY_DB, default 'coinswarm')
and SKIPS if the data isn't present. It never writes.

Marked `replay` + `slow` + `requires_db`; not part of the default fast suite.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from Fast_Swarm.Infrastructure.Services.regime_detection_service import get_regime_detection

pytestmark = [pytest.mark.requires_db, pytest.mark.slow]

# The historical BTC drawdown window the regime should have caught.
REPLAY_START = datetime(2025, 1, 1, tzinfo=UTC)
REPLAY_END = datetime(2026, 5, 20, tzinfo=UTC)
STEP = timedelta(days=3)  # ~170 detect() calls; weekly would be too coarse, hourly too slow.

# Minimum DEFENSIVE 3-day steps expected across a 16-month bear span. Conservative:
# on broken main this is 0; a working detector should fire well above this.
MIN_DEFENSIVE_STEPS = 5


def _data_db_url() -> str:
    user = os.environ.get("POSTGRES_USER", "coinswarm")
    pwd = os.environ.get("POSTGRES_PASSWORD", "coinswarm_dev_2024")
    host = os.environ.get("POSTGRES_HOST", "localhost")
    port = os.environ.get("POSTGRES_PORT", "5432")
    db = os.environ.get("REPLAY_DB", "coinswarm")  # live data DB, NOT coinswarm_test
    return f"postgresql+psycopg://{user}:{pwd}@{host}:{port}/{db}"


@pytest.fixture
async def data_session() -> AsyncSession:  # type: ignore[misc]
    """SAVEPOINT-isolated session against the live candle-data DB.

    detect() commits internally (writes a regime_observations row). To keep this
    test READ-ONLY against production data, we bind the session to a connection
    with an open outer transaction and join_transaction_mode='create_savepoint',
    so each internal commit only releases a savepoint; teardown rolls the outer
    transaction back -> zero rows persisted to the live DB. Skips if data absent.
    """
    from sqlalchemy.orm import sessionmaker

    engine = create_async_engine(_data_db_url(), echo=False, future=True)

    # Guard on a throwaway connection first.
    async with engine.connect() as probe:
        try:
            cnt = (
                await probe.execute(
                    text(
                        "SELECT count(*) FROM enhanced_candles "
                        "WHERE symbol = 'BTC' AND timeframe = '1d' "
                        "AND time >= :start AND time <= :end"
                    ),
                    {"start": REPLAY_START, "end": REPLAY_END},
                )
            ).scalar_one()
        except Exception as exc:  # table missing / wrong DB
            await engine.dispose()
            pytest.skip(f"replay data unavailable: {exc}")
        if not cnt or cnt < 200:
            await engine.dispose()
            pytest.skip(f"insufficient BTC 1d enriched candles for replay ({cnt})")

    connection = await engine.connect()
    outer_tx = await connection.begin()
    maker = sessionmaker(
        bind=connection,
        class_=AsyncSession,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    async with maker() as session:
        try:
            yield session
        finally:
            await session.close()
            try:
                if outer_tx.is_active:
                    await outer_tx.rollback()  # discard all detect() writes
            except Exception:
                pass
            await connection.close()
    await engine.dispose()


async def test_defensive_fires_during_btc_drawdown(data_session: AsyncSession):
    svc = get_regime_detection()

    timeline: list[tuple[str, str]] = []
    t = REPLAY_START
    while t <= REPLAY_END:
        try:
            obs = await svc.detect(data_session, as_of_time=t)
            bp = getattr(obs, "bear_protection", "NEUTRAL")
        except Exception:
            bp = "ERROR"
        timeline.append((t.date().isoformat(), bp))
        t += STEP

    counts = {"DEFENSIVE": 0, "NEUTRAL": 0, "AGGRESSIVE": 0, "ERROR": 0}
    for _, bp in timeline:
        counts[bp] = counts.get(bp, 0) + 1

    # Log a compact timeline of regime changes for eyeballing.
    changes = [timeline[0]] + [timeline[i] for i in range(1, len(timeline)) if timeline[i][1] != timeline[i - 1][1]]
    print(f"[replay] steps={len(timeline)} counts={counts}")
    print(f"[replay] regime transitions: {changes}")

    assert counts["ERROR"] == 0, "regime detection raised on some historical steps"
    assert counts["DEFENSIVE"] >= MIN_DEFENSIVE_STEPS, (
        f"DEFENSIVE fired only {counts['DEFENSIVE']} times across the BTC bear window; "
        f"bear protection is not engaging (expected >= {MIN_DEFENSIVE_STEPS})"
    )
