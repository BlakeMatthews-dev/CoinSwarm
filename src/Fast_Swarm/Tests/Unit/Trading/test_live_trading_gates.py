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
