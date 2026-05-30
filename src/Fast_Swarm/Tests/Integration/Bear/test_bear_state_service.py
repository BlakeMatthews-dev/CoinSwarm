"""Integration tests for BearStateService against real Postgres.

Exercises the detect-skipping path (apply_historical) so the test is
self-contained: it inserts its own regime_observations rather than depending on
candle data. Verifies:
  - hysteresis output is persisted to the single-row bear_protection_state table,
  - sticky DEFENSIVE survives a NEUTRAL within the cooldown,
  - DEFENSIVE releases once the cooldown window is clear,
  - restart resilience: a fresh BearStateService (empty in-memory cache) reads
    the persisted regime from the DB via get_current().

Uses the SAVEPOINT db_session fixture, so every row (including committed upserts)
rolls back at teardown.
"""

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlmodel.ext.asyncio.session import AsyncSession

from Fast_Swarm.Infrastructure.Services.bear_protection_service import Regime
from Fast_Swarm.Infrastructure.Services.bear_state_service import BearStateService
from Fast_Swarm.Trading.Models.live_roster_models import RegimeObservation

pytestmark = pytest.mark.requires_db

T0 = datetime(2025, 6, 1, 0, 0, 0, tzinfo=UTC)


async def _add_obs(session: AsyncSession, observed_at: datetime, bp: str) -> None:
    session.add(RegimeObservation(observed_at=observed_at, bear_protection=bp))
    await session.flush()


async def _persisted_regime(session: AsyncSession) -> str | None:
    row = (await session.execute(text("SELECT regime FROM bear_protection_state WHERE scope = 'global'"))).fetchone()
    return row[0] if row else None


async def test_apply_historical_persists_defensive(db_session: AsyncSession):
    await _add_obs(db_session, T0, "DEFENSIVE")
    svc = BearStateService()

    state = await svc.apply_historical(db_session, as_of=T0)

    assert state.regime is Regime.DEFENSIVE
    assert await _persisted_regime(db_session) == "DEFENSIVE"


async def test_defensive_sticky_within_cooldown(db_session: AsyncSession):
    svc = BearStateService()
    await _add_obs(db_session, T0, "DEFENSIVE")
    await svc.apply_historical(db_session, as_of=T0)  # persists DEFENSIVE as prior

    await _add_obs(db_session, T0 + timedelta(hours=1), "NEUTRAL")
    state = await svc.apply_historical(db_session, as_of=T0 + timedelta(hours=1))

    # DEFENSIVE at T0 is still inside the 4h cooldown window at T0+1h.
    assert state.regime is Regime.DEFENSIVE
    assert await _persisted_regime(db_session) == "DEFENSIVE"


async def test_defensive_releases_after_cooldown_clear(db_session: AsyncSession):
    svc = BearStateService()
    await _add_obs(db_session, T0, "DEFENSIVE")
    await svc.apply_historical(db_session, as_of=T0)

    for h in (1, 2, 3, 4, 5):
        await _add_obs(db_session, T0 + timedelta(hours=h), "NEUTRAL")
    state = await svc.apply_historical(db_session, as_of=T0 + timedelta(hours=5))

    # At T0+5h the cooldown window starts at T0+1h; the DEFENSIVE at T0 is gone.
    assert state.regime is Regime.NEUTRAL
    assert await _persisted_regime(db_session) == "NEUTRAL"


async def test_restart_resilience_get_current_reads_db(db_session: AsyncSession):
    # First service persists DEFENSIVE.
    svc1 = BearStateService()
    await _add_obs(db_session, T0, "DEFENSIVE")
    await svc1.apply_historical(db_session, as_of=T0)

    # A fresh service (simulating a container restart) has an empty cache and
    # must recover the regime from the persisted row, not flicker to NEUTRAL.
    svc2 = BearStateService()
    assert svc2._cached is None  # cold cache
    recovered = await svc2.get_current(db_session)
    assert recovered.regime is Regime.DEFENSIVE
