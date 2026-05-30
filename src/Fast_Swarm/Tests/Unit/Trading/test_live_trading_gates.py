"""
Live-trading safety gates (Config/live_trading_gates.py).

Flag helpers + the long-only short-block predicate. All flags default OFF so the
live path is unchanged unless explicitly enabled (regression-safe).
"""

import os
from unittest import mock

import pytest

from Fast_Swarm.Config.live_trading_gates import (
    is_short_signal,
    long_only_enabled,
    min_alpha_pct,
    min_alpha_regimes,
    min_sortino,
    passes_multi_regime_alpha,
    passes_sortino_gate,
    position_cap_escalator_enabled,
    require_positive_alpha_enabled,
)


# ------------------------------------------ Sortino gate (the canary bar)
def test_sortino_gate_blocks_none():
    assert passes_sortino_gate(None) is False


def test_sortino_gate_floor_default_half():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("LIVE_MIN_SORTINO", None)
        assert min_sortino() == 0.5
        assert passes_sortino_gate(0.49) is False
        assert passes_sortino_gate(0.5) is True
        assert passes_sortino_gate(2.0) is True
        assert passes_sortino_gate(-1.0) is False


def test_sortino_gate_env_floor_and_explicit():
    with mock.patch.dict(os.environ, {"LIVE_MIN_SORTINO": "1.0"}):
        assert min_sortino() == 1.0
        assert passes_sortino_gate(0.8) is False
        assert passes_sortino_gate(1.2) is True
    assert passes_sortino_gate(0.3, floor=0.2) is True
    assert passes_sortino_gate(0.1, floor=0.2) is False

_FLAGS = [
    ("LONG_ONLY", long_only_enabled),
    ("LIVE_POSITION_CAP_ESCALATOR_ENABLED", position_cap_escalator_enabled),
    ("LIVE_REQUIRE_POSITIVE_ALPHA", require_positive_alpha_enabled),
]


@pytest.mark.parametrize("env,fn", _FLAGS)
def test_flag_default_off(env, fn):
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop(env, None)
        assert fn() is False


@pytest.mark.parametrize("env,fn", _FLAGS)
@pytest.mark.parametrize("val", ["true", "1", "yes", "on", "TRUE", "On"])
def test_flag_truthy(env, fn, val):
    with mock.patch.dict(os.environ, {env: val}):
        assert fn() is True


@pytest.mark.parametrize("env,fn", _FLAGS)
@pytest.mark.parametrize("val", ["false", "0", "no", "off", ""])
def test_flag_falsy(env, fn, val):
    with mock.patch.dict(os.environ, {env: val}):
        assert fn() is False


@pytest.mark.parametrize(
    "signal,expected",
    [
        ("sell", True),
        ("short", True),
        ("SHORT", True),
        ("Sell", True),
        ("buy", False),
        ("long", False),
        ("close", False),
        ("", False),
        (None, False),
    ],
)
def test_is_short_signal(signal, expected):
    assert is_short_signal(signal) is expected


# ---------------------------------------- gate 2: position-cap escalator tiers
import time

from Fast_Swarm.Validation.live_trading_validator import get_live_position_cap_usd

_DAY = 86400


def test_cap_escalator_day1_tier():
    started = time.time() - 0.5 * _DAY  # 12h ago
    assert get_live_position_cap_usd(started) == 50.0


def test_cap_escalator_week1_tier():
    started = time.time() - 3 * _DAY  # 3 days ago
    assert get_live_position_cap_usd(started) == 100.0


def test_cap_escalator_month1_tier():
    started = time.time() - 20 * _DAY  # 20 days ago
    assert get_live_position_cap_usd(started) == 500.0


def test_cap_escalator_env_overrides():
    started = time.time() - 0.5 * _DAY
    with mock.patch.dict(os.environ, {"LIVE_POSITION_CAP_USD_DAY1": "5"}):
        assert get_live_position_cap_usd(started) == 5.0


def test_cap_escalator_is_monotonic_nondecreasing():
    now = time.time()
    day1 = get_live_position_cap_usd(now - 0.5 * _DAY)
    week1 = get_live_position_cap_usd(now - 3 * _DAY)
    month1 = get_live_position_cap_usd(now - 20 * _DAY)
    assert day1 <= week1 <= month1


# ------------------ gate 3: positive BTC alpha across 2+ regimes (the bar)
def test_multi_regime_gate_blocks_empty():
    # No per-regime alpha data => unproven agent never enrolled.
    assert passes_multi_regime_alpha(None) is False
    assert passes_multi_regime_alpha({}) is False


def test_multi_regime_gate_needs_two_positive_regimes():
    # one positive regime is not enough (default min_regimes=2)
    assert passes_multi_regime_alpha({"bull": 10.0, "bear": -2.0}) is False
    # two positive regimes clears it
    assert passes_multi_regime_alpha({"bull": 10.0, "sideways": 0.5}) is True


def test_multi_regime_gate_nonpositive_excluded():
    # zero / negative regimes don't count toward the 2
    assert passes_multi_regime_alpha({"bull": 0.0, "bear": 5.0, "sideways": -1.0}) is False
    assert passes_multi_regime_alpha({"bull": 1.0, "bear": 5.0, "sideways": -1.0}) is True


def test_multi_regime_gate_respects_explicit_args():
    alphas = {"bull": 3.0, "bear": 4.0, "sideways": 6.0}
    # require 3 regimes -> passes (all 3 positive)
    assert passes_multi_regime_alpha(alphas, min_regimes=3) is True
    # raise the alpha threshold to 5 -> only 1 regime qualifies -> fails 2-of
    assert passes_multi_regime_alpha(alphas, min_alpha=5.0) is False


def test_min_alpha_regimes_default_and_override():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("LIVE_MIN_ALPHA_REGIMES", None)
        assert min_alpha_regimes() == 2
    with mock.patch.dict(os.environ, {"LIVE_MIN_ALPHA_REGIMES": "3"}):
        assert min_alpha_regimes() == 3
        assert passes_multi_regime_alpha({"bull": 1.0, "bear": 1.0}) is False  # only 2


def test_min_alpha_pct_default_and_override():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("LIVE_MIN_ALPHA_PCT", None)
        assert min_alpha_pct() == 0.0
    with mock.patch.dict(os.environ, {"LIVE_MIN_ALPHA_PCT": "5"}):
        assert min_alpha_pct() == 5.0
        # env threshold flows through: regimes must exceed 5 to count
        assert passes_multi_regime_alpha({"bull": 3.0, "bear": 4.0}) is False
        assert passes_multi_regime_alpha({"bull": 7.0, "bear": 8.0}) is True


@pytest.mark.requires_db
async def test_btc_regime_alphas_query(db_session):
    """btc_regime_alphas returns per-regime mean BTC alpha from agent_backtest_runs."""
    from sqlalchemy import text

    from Fast_Swarm.Agents.Services.backtest_service import btc_regime_alphas

    aid = "test-alpha-gate-agent"
    await db_session.execute(text("DELETE FROM agent_backtest_runs WHERE agent_id = :a"), {"a": aid})
    rows = [
        {"a": aid, "s": "BTC", "tf": "1h", "st": 1, "et": 2, "rg": "bull", "alpha": 10.0},
        {"a": aid, "s": "BTC", "tf": "1h", "st": 3, "et": 4, "rg": "bull", "alpha": 20.0},
        {"a": aid, "s": "BTC", "tf": "1h", "st": 5, "et": 6, "rg": "bear", "alpha": -4.0},
        {"a": aid, "s": "ETH", "tf": "1h", "st": 1, "et": 2, "rg": "bull", "alpha": 99.0},
    ]
    for r in rows:
        await db_session.execute(
            text(
                "INSERT INTO agent_backtest_runs (agent_id, symbol, timeframe, start_ts, end_ts, regime, alpha_pct) "
                "VALUES (:a, :s, :tf, :st, :et, :rg, :alpha)"
            ),
            r,
        )
    await db_session.flush()

    got = await btc_regime_alphas(db_session, aid, "BTC")
    assert got["bull"] == pytest.approx(15.0)  # mean(10, 20)
    assert got["bear"] == pytest.approx(-4.0)
    assert "ETH" not in str(got)  # ETH rows excluded (symbol filter)
    # only 1 positive BTC regime (bull) -> does not clear the 2-regime bar
    assert passes_multi_regime_alpha(got) is False

    await db_session.execute(text("DELETE FROM agent_backtest_runs WHERE agent_id = :a"), {"a": aid})
