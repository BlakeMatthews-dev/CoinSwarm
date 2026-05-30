"""
Unit tests for the fixed-TP/SL detection + discovery-time rejection gate.

Project rule: pattern exits must be trailing-stop or indicator-based only --
never a fixed take-profit / stop-loss. Time-based exits (max_hold_periods /
timeout_bars) are NOT TP/SL and remain allowed.
"""

import os
from unittest import mock

from Fast_Swarm.Validation.pattern_validator import has_fixed_tp_sl


# --------------------------------------------------------- detector: positives
def test_dict_with_take_profit_pct_is_fixed():
    assert has_fixed_tp_sl({"take_profit_pct": 0.25, "stop_loss_pct": 0.1}) is True


def test_dict_with_take_profit_key_is_fixed():
    assert has_fixed_tp_sl({"take_profit": 1.05}) is True


def test_dict_with_stop_loss_key_is_fixed():
    assert has_fixed_tp_sl({"stop_loss": 0.95}) is True


def test_nested_conditions_list_with_tp_indicator_is_fixed():
    exit_conditions = {"conditions": [{"indicator": "take_profit", "operator": ">", "value": 1.05}]}
    assert has_fixed_tp_sl(exit_conditions) is True


def test_flat_list_with_sl_type_is_fixed():
    assert has_fixed_tp_sl([{"type": "stop_loss", "value": 0.9}]) is True


# --------------------------------------------------------- detector: negatives
def test_indicator_exit_is_not_fixed():
    exit_conditions = [{"indicator": "rsi_14", "operator": ">", "value": 70}]
    assert has_fixed_tp_sl(exit_conditions) is False


def test_dict_with_only_conditions_is_not_fixed():
    exit_conditions = {"conditions": [{"indicator": "macd", "operator": "<", "value": 0}]}
    assert has_fixed_tp_sl(exit_conditions) is False


def test_time_based_exit_is_allowed():
    # max_hold_periods / timeout_bars are NOT TP/SL.
    assert has_fixed_tp_sl({"max_hold_periods": 24}) is False
    assert has_fixed_tp_sl({"timeout_bars": 100}) is False


def test_empty_and_none_are_not_fixed():
    assert has_fixed_tp_sl([]) is False
    assert has_fixed_tp_sl({}) is False
    assert has_fixed_tp_sl(None) is False


# --------------------------------------------------------- discovery gate (flag)
def _proposal(exit_conditions):
    return {
        "name": "Test Pattern",
        "entry_conditions": [{"indicator": "rsi_14", "operator": "<", "value": 30}],
        "exit_conditions": exit_conditions,
    }


def _make_discovery():
    from Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

    return PatternDiscoveryScheduler(interval_hours=6)


def test_discovery_rejects_fixed_tp_sl_when_flag_on():
    import json

    disc = _make_discovery()
    payload = json.dumps({"patterns": [
        _proposal({"take_profit_pct": 0.25, "stop_loss_pct": 0.1}),
        _proposal([{"indicator": "rsi_14", "operator": ">", "value": 70}]),
    ]})
    with mock.patch.dict(os.environ, {"REJECT_FIXED_TP_SL": "true"}):
        parsed = disc._parse_patterns(payload)
    assert len(parsed) == 1  # fixed-TP/SL proposal dropped, indicator one kept
    assert has_fixed_tp_sl(parsed[0]["exit_conditions"]) is False


def test_discovery_keeps_fixed_tp_sl_when_flag_off():
    import json

    disc = _make_discovery()
    payload = json.dumps({"patterns": [
        _proposal({"take_profit_pct": 0.25, "stop_loss_pct": 0.1}),
        _proposal([{"indicator": "rsi_14", "operator": ">", "value": 70}]),
    ]})
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("REJECT_FIXED_TP_SL", None)
        parsed = disc._parse_patterns(payload)
    assert len(parsed) == 2  # default OFF -> both kept (current behaviour)
