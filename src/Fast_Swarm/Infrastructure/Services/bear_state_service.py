"""Bear State Service.

Orchestrates:
  1. RegimeDetectionService.detect() -- writes a new regime_observations row.
  2. Queries the cooldown window of observations for hysteresis input.
  3. BearProtectionHysteresisService.apply() -- computes sticky regime.
  4. Upserts bear_protection_state (single DB row keyed by scope='global').
  5. Returns the current RegimeState.

Consumed by:
  - bear_state_refresh_loop (Main.py) every 5 minutes.
  - paper_trading_loop and live_trading_loop each tick (cheap 1-row SELECT).
"""

from __future__ import annotations

import logging
import os
from datetime import UTC, datetime, timedelta

from sqlalchemy import text
from sqlmodel.ext.asyncio.session import AsyncSession

from Fast_Swarm.Infrastructure.Services.bear_protection_service import (
    BearProtectionHysteresisService,
    Regime,
    RegimeConfig,
    RegimeState,
)
from Fast_Swarm.Infrastructure.Services.regime_detection_service import get_regime_detection
from Fast_Swarm.Trading.Models.live_roster_models import RegimeObservation

logger = logging.getLogger(__name__)

_SCOPE = "global"

# Cooldown from environment, defaulting to 240 min (4 hours).
_COOLDOWN_MINUTES = int(os.environ.get("BEAR_DEFENSIVE_COOLDOWN_MINUTES", "240"))

# Query window: fetch observations spanning cooldown + 1h buffer so the
# hysteresis function always has enough history to evaluate the window boundary.
_WINDOW_BUFFER_MINUTES = 60


class BearStateService:
    """Refresh and retrieve the sticky bear-protection regime."""

    def __init__(self) -> None:
        self._config = RegimeConfig(defensive_cooldown_minutes=_COOLDOWN_MINUTES)
        self._hysteresis = BearProtectionHysteresisService()
        self._cached: RegimeState | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def refresh(self, session: AsyncSession) -> RegimeState:
        """Run RegimeDetectionService, apply hysteresis, upsert state row.

        Called by bear_state_refresh_loop (every 5 min).
        """
        # Step 1: produce a new observation row.
        await get_regime_detection().detect(session)

        # Step 2: fetch the cooldown window of observations.
        observations = await self._fetch_window(session)

        # Step 3: read the previously persisted regime as prior state.
        prior = await self._read_prior(session)

        # Step 4: apply hysteresis.
        now = datetime.now(UTC)
        new_state = self._hysteresis.apply(observations, prior, now, self._config)

        # Step 5: persist and cache.
        await self._upsert(session, new_state)
        self._cached = new_state
        return new_state

    async def apply_historical(
        self, session: AsyncSession, as_of: datetime
    ) -> RegimeState:
        """Apply hysteresis at a specific historical time without calling detect().

        Used by the warmup replay loop, which already called detect() for the day.
        The window is anchored to `as_of` so it reads observations from that
        simulated point in time, not from wall-clock now.
        """
        observations = await self._fetch_window(session, as_of=as_of)
        prior = await self._read_prior(session)
        new_state = self._hysteresis.apply(observations, prior, as_of, self._config)
        await self._upsert(session, new_state)
        self._cached = new_state
        return new_state

    async def get_current(self, session: AsyncSession) -> RegimeState:
        """Return the current sticky regime.

        Fast path: in-memory cache (set by refresh).
        Cold-start path: reads the persisted bear_protection_state row directly.
        The DB row IS the output of the last hysteresis run; no need to re-derive.
        If no DB row exists yet, calls refresh() once to bootstrap.
        """
        if self._cached is not None:
            return self._cached

        prior = await self._read_prior(session)
        if prior is not None:
            self._cached = prior
            return prior

        # No DB row yet (pre-first refresh). Bootstrap by running a full refresh.
        return await self.refresh(session)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _fetch_window(
        self, session: AsyncSession, as_of: datetime | None = None
    ) -> list[RegimeObservation]:
        now = as_of or datetime.now(UTC)
        window_minutes = _COOLDOWN_MINUTES + _WINDOW_BUFFER_MINUTES
        cutoff = now - timedelta(minutes=window_minutes)
        rows = await session.execute(
            text(
                "SELECT id, observed_at, btc_price, sol_price, eth_price, "
                "bear_protection, probabilities, asset_scores, derivatives "
                "FROM regime_observations "
                "WHERE observed_at >= :cutoff "
                "ORDER BY observed_at ASC"
            ),
            {"cutoff": cutoff},
        )
        result = []
        for row in rows.fetchall():
            obs = RegimeObservation(
                id=row[0],
                observed_at=row[1],
                btc_price=float(row[2]) if row[2] is not None else None,
                sol_price=float(row[3]) if row[3] is not None else None,
                eth_price=float(row[4]) if row[4] is not None else None,
                bear_protection=row[5] or "NEUTRAL",
            )
            result.append(obs)
        return result

    async def _read_prior(self, session: AsyncSession) -> RegimeState | None:
        rows = await session.execute(
            text(
                "SELECT regime, regime_since, triggered_by "
                "FROM bear_protection_state WHERE scope = :scope"
            ),
            {"scope": _SCOPE},
        )
        row = rows.fetchone()
        if row is None:
            return None
        regime_enum = Regime[row[0]] if row[0] in Regime.__members__ else Regime.NEUTRAL
        cfg = self._config
        mp = {Regime.DEFENSIVE: cfg.defensive_max, Regime.AGGRESSIVE: cfg.aggressive_max,
              Regime.NEUTRAL: cfg.neutral_max}[regime_enum]
        return RegimeState(
            regime=regime_enum,
            max_position=mp,
            triggered_by=row[2] or "db_recovered",
            since=row[1],
        )

    async def _upsert(self, session: AsyncSession, state: RegimeState) -> None:
        now = datetime.now(UTC)
        await session.execute(
            text(
                "INSERT INTO bear_protection_state "
                "(scope, regime, regime_since, raw_regime, triggered_by, updated_at) "
                "VALUES (:scope, :regime, :regime_since, :raw_regime, :triggered_by, :updated_at) "
                "ON CONFLICT (scope) DO UPDATE SET "
                "regime = EXCLUDED.regime, "
                "regime_since = EXCLUDED.regime_since, "
                "raw_regime = EXCLUDED.raw_regime, "
                "triggered_by = EXCLUDED.triggered_by, "
                "updated_at = EXCLUDED.updated_at"
            ),
            {
                "scope": _SCOPE,
                "regime": state.regime.value,
                "regime_since": state.since,
                "raw_regime": state.regime.value,
                "triggered_by": state.triggered_by,
                "updated_at": now,
            },
        )
        await session.commit()


# Singleton
_bear_state: BearStateService | None = None


def get_bear_state_service() -> BearStateService:
    global _bear_state
    if _bear_state is None:
        _bear_state = BearStateService()
    return _bear_state
