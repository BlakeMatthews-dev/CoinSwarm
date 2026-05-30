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
    passes_alpha_gate,
    position_cap_escalator_enabled,
    require_positive_alpha_enabled,
)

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


# ---------------------------------------- gate 3: positive-alpha enrollment
def test_alpha_gate_blocks_none_data():
    # No backtested-alpha data for the symbol => unproven agent never enrolled.
    assert passes_alpha_gate(None) is False


def test_alpha_gate_blocks_nonpositive():
    assert passes_alpha_gate(0.0) is False
    assert passes_alpha_gate(-3.2) is False


def test_alpha_gate_allows_positive():
    assert passes_alpha_gate(0.01) is True
    assert passes_alpha_gate(14.5) is True


def test_alpha_gate_respects_min_threshold():
    # explicit threshold arg
    assert passes_alpha_gate(2.0, min_alpha=5.0) is False
    assert passes_alpha_gate(6.0, min_alpha=5.0) is True


def test_min_alpha_pct_default_and_override():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("LIVE_MIN_ALPHA_PCT", None)
        assert min_alpha_pct() == 0.0
    with mock.patch.dict(os.environ, {"LIVE_MIN_ALPHA_PCT": "5"}):
        assert min_alpha_pct() == 5.0
        # env threshold flows through passes_alpha_gate when min_alpha omitted
        assert passes_alpha_gate(3.0) is False
        assert passes_alpha_gate(7.0) is True


@pytest.mark.requires_db
async def test_mean_symbol_alpha_query(db_session):
    """_mean_symbol_alpha averages agent_backtest_runs.alpha_pct for the base symbol."""
    from sqlalchemy import text

    from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

    aid = "test-alpha-gate-agent"
    await db_session.execute(text("DELETE FROM agent_backtest_runs WHERE agent_id = :a"), {"a": aid})
    rows = [
        {"a": aid, "s": "BTC", "tf": "1h", "st": 1, "et": 2, "alpha": 10.0},
        {"a": aid, "s": "BTC", "tf": "1h", "st": 3, "et": 4, "alpha": 20.0},
        {"a": aid, "s": "ETH", "tf": "1h", "st": 1, "et": 2, "alpha": -5.0},
    ]
    for r in rows:
        await db_session.execute(
            text(
                "INSERT INTO agent_backtest_runs (agent_id, symbol, timeframe, start_ts, end_ts, alpha_pct) "
                "VALUES (:a, :s, :tf, :st, :et, :alpha)"
            ),
            r,
        )
    await db_session.flush()

    svc = AgentLiveTradingService(use_sandbox=True)
    # 'BTC-USDT' normalizes to base 'BTC'; mean(10, 20) = 15
    assert await svc._mean_symbol_alpha(db_session, aid, "BTC-USDT") == pytest.approx(15.0)
    # negative-alpha symbol
    assert await svc._mean_symbol_alpha(db_session, aid, "ETH-USDT") == pytest.approx(-5.0)
    # no data => None
    assert await svc._mean_symbol_alpha(db_session, aid, "SOL-USDT") is None

    await db_session.execute(text("DELETE FROM agent_backtest_runs WHERE agent_id = :a"), {"a": aid})
