"""EDD: pure-function tests for BearProtectionHysteresisService.apply().

The hysteresis layer is the heart of bear protection: it turns a stream of raw
DEFENSIVE/NEUTRAL/AGGRESSIVE regime observations into a single sticky regime so
that noisy NEUTRAL readings mid-downtrend do not prematurely release the defense.

Contract (priority order):
  1. latest AGGRESSIVE                       -> AGGRESSIVE (instant override)
  2. latest DEFENSIVE                        -> DEFENSIVE (instant entry)
  3. latest NEUTRAL, prior DEFENSIVE:
       any DEFENSIVE within cooldown window  -> stay DEFENSIVE
       else                                  -> NEUTRAL
  4. latest NEUTRAL, prior AGGRESSIVE        -> NEUTRAL (one-shot, asymmetric)
  5. default                                 -> NEUTRAL

These are pure assertions: no DB, no I/O. Observations are duck-typed via the
make_regime_observation factory.
"""

from datetime import UTC, datetime, timedelta

import pytest

from Fast_Swarm.Infrastructure.Services.bear_protection_service import (
    BearProtectionHysteresisService,
    Regime,
    RegimeConfig,
    RegimeState,
)
from Fast_Swarm.Tests.Fixtures.factories import make_regime_observation

T0 = datetime(2025, 1, 1, 0, 0, 0, tzinfo=UTC)
COOLDOWN_MIN = 240  # 4 hours, the default


@pytest.fixture
def svc() -> BearProtectionHysteresisService:
    return BearProtectionHysteresisService()


@pytest.fixture
def cfg() -> RegimeConfig:
    return RegimeConfig(defensive_cooldown_minutes=COOLDOWN_MIN)


def _prior(regime: Regime, since: datetime, cfg: RegimeConfig) -> RegimeState:
    """Construct a prior persisted RegimeState (as the DB row would yield)."""
    max_pos = {
        Regime.DEFENSIVE: cfg.defensive_max,
        Regime.NEUTRAL: cfg.neutral_max,
        Regime.AGGRESSIVE: cfg.aggressive_max,
    }[regime]
    return RegimeState(regime=regime, max_position=max_pos, triggered_by="prior", since=since)


# ---------------------------------------------------------------------------
# Core hysteresis contract (the five plan cases)
# ---------------------------------------------------------------------------


def test_defensive_sticky_within_cooldown(svc, cfg):
    """DEFENSIVE at t0; NEUTRAL at t0+1h -> still DEFENSIVE (inside cooldown)."""
    obs = [
        make_regime_observation(T0, "DEFENSIVE"),
        make_regime_observation(T0 + timedelta(hours=1), "NEUTRAL"),
    ]
    prior = _prior(Regime.DEFENSIVE, T0, cfg)
    state = svc.apply(obs, prior, now=T0 + timedelta(hours=1), config=cfg)
    assert state.regime == Regime.DEFENSIVE
    assert state.since == T0  # stickiness preserves the original trigger time


def test_defensive_releases_after_cooldown_clear(svc, cfg):
    """DEFENSIVE at t0; NEUTRAL continuously through t0+4h+1min -> NEUTRAL."""
    obs = [
        make_regime_observation(T0, "DEFENSIVE"),
        make_regime_observation(T0 + timedelta(hours=1), "NEUTRAL"),
        make_regime_observation(T0 + timedelta(hours=2), "NEUTRAL"),
        make_regime_observation(T0 + timedelta(hours=3), "NEUTRAL"),
        make_regime_observation(T0 + timedelta(hours=4, minutes=1), "NEUTRAL"),
    ]
    prior = _prior(Regime.DEFENSIVE, T0, cfg)
    now = T0 + timedelta(hours=4, minutes=1)
    state = svc.apply(obs, prior, now=now, config=cfg)
    assert state.regime == Regime.NEUTRAL


def test_defensive_rearms_on_new_defensive(svc, cfg):
    """DEFENSIVE t0; NEUTRAL t0+3h; DEFENSIVE t0+3.5h; NEUTRAL through t0+5h -> DEFENSIVE."""
    obs = [
        make_regime_observation(T0, "DEFENSIVE"),
        make_regime_observation(T0 + timedelta(hours=3), "NEUTRAL"),
        make_regime_observation(T0 + timedelta(hours=3, minutes=30), "DEFENSIVE"),
        make_regime_observation(T0 + timedelta(hours=5), "NEUTRAL"),
    ]
    prior = _prior(Regime.DEFENSIVE, T0, cfg)
    now = T0 + timedelta(hours=5)
    state = svc.apply(obs, prior, now=now, config=cfg)
    # The re-arming DEFENSIVE at t0+3.5h is inside the (now-4h)=t0+1h window.
    assert state.regime == Regime.DEFENSIVE


def test_aggressive_overrides_defensive_instantly(svc, cfg):
    """DEFENSIVE at t0; AGGRESSIVE at t0+10min -> AGGRESSIVE (instant override)."""
    obs = [
        make_regime_observation(T0, "DEFENSIVE"),
        make_regime_observation(T0 + timedelta(minutes=10), "AGGRESSIVE"),
    ]
    prior = _prior(Regime.DEFENSIVE, T0, cfg)
    state = svc.apply(obs, prior, now=T0 + timedelta(minutes=10), config=cfg)
    assert state.regime == Regime.AGGRESSIVE
    assert state.max_position == cfg.aggressive_max


def test_aggressive_releases_to_neutral_immediately(svc, cfg):
    """AGGRESSIVE at t0; NEUTRAL at t0+1min -> NEUTRAL (asymmetric, no cooldown)."""
    obs = [
        make_regime_observation(T0, "AGGRESSIVE"),
        make_regime_observation(T0 + timedelta(minutes=1), "NEUTRAL"),
    ]
    prior = _prior(Regime.AGGRESSIVE, T0, cfg)
    state = svc.apply(obs, prior, now=T0 + timedelta(minutes=1), config=cfg)
    assert state.regime == Regime.NEUTRAL


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_observations_defaults_neutral(svc, cfg):
    """No observations -> NEUTRAL (safe default)."""
    state = svc.apply([], None, now=T0, config=cfg)
    assert state.regime == Regime.NEUTRAL
    assert state.triggered_by == "no_observations"


def test_defensive_from_cold_start(svc, cfg):
    """Latest DEFENSIVE with no prior state -> DEFENSIVE."""
    obs = [make_regime_observation(T0, "DEFENSIVE")]
    state = svc.apply(obs, None, now=T0, config=cfg)
    assert state.regime == Regime.DEFENSIVE


def test_neutral_from_cold_start(svc, cfg):
    """Latest NEUTRAL with no prior state -> NEUTRAL."""
    obs = [make_regime_observation(T0, "NEUTRAL")]
    state = svc.apply(obs, None, now=T0, config=cfg)
    assert state.regime == Regime.NEUTRAL


def test_neutral_prior_neutral_stays_neutral(svc, cfg):
    """Prior NEUTRAL + latest NEUTRAL -> NEUTRAL (no spurious transition)."""
    obs = [make_regime_observation(T0 + timedelta(hours=1), "NEUTRAL")]
    prior = _prior(Regime.NEUTRAL, T0, cfg)
    state = svc.apply(obs, prior, now=T0 + timedelta(hours=1), config=cfg)
    assert state.regime == Regime.NEUTRAL
    assert state.since == T0  # NEUTRAL since preserved from prior


def test_cooldown_boundary_defensive_just_inside(svc, cfg):
    """DEFENSIVE exactly at the window edge (now-cooldown) keeps DEFENSIVE."""
    now = T0 + timedelta(minutes=COOLDOWN_MIN)
    # DEFENSIVE observation sits exactly at window_start = now - cooldown = T0.
    obs = [
        make_regime_observation(T0, "DEFENSIVE"),
        make_regime_observation(now, "NEUTRAL"),
    ]
    prior = _prior(Regime.DEFENSIVE, T0, cfg)
    state = svc.apply(obs, prior, now=now, config=cfg)
    # >= window_start is inclusive, so the boundary observation still counts.
    assert state.regime == Regime.DEFENSIVE


def test_position_limits_per_regime(svc, cfg):
    """max_position reflects the regime: DEFENSIVE 0, NEUTRAL 0.65, AGGRESSIVE 0.90."""
    d = svc.apply([make_regime_observation(T0, "DEFENSIVE")], None, now=T0, config=cfg)
    n = svc.apply([make_regime_observation(T0, "NEUTRAL")], None, now=T0, config=cfg)
    a = svc.apply([make_regime_observation(T0, "AGGRESSIVE")], None, now=T0, config=cfg)
    assert d.max_position == 0.0
    assert n.max_position == pytest.approx(0.65)
    assert a.max_position == pytest.approx(0.90)
