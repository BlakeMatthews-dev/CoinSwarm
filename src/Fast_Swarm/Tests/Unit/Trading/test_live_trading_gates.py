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
