"""
Unit tests for the asset-selection gate (Config/asset_selection.py).

Pins the crucible verdict as a trading constraint:
  - BTC core: always allowed
  - ETH: only bull / recovery regimes
  - SOL: excluded from new entries
  - per-agent `traits["assets"]` whitelist narrows further
  - flag OFF => no gating (regression-safe)
"""

import os
from unittest import mock

import pytest

from Fast_Swarm.Config.asset_selection import (
    DEFAULT_CONFIG,
    asset_selection_enabled,
    entry_allowed,
    get_gate_stats,
    normalize_asset,
    record_block,
    reset_gate_stats,
)


# ---------------------------------------------------------------- normalize
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("BTC-USDT", "BTC"),
        ("BTC/USDT", "BTC"),
        ("BTCUSDT", "BTC"),
        ("BTCUSDC", "BTC"),
        ("ETH_USDT", "ETH"),
        ("sol-usdt", "SOL"),
        ("BTC", "BTC"),
        ("", ""),
    ],
)
def test_normalize_asset(raw, expected):
    assert normalize_asset(raw) == expected


# ------------------------------------------------------------- happy path
def test_btc_core_always_allowed():
    for regime in ("bull", "bear", "crash", "sideways", "recovery", "unknown"):
        ok, _ = entry_allowed("BTC-USDT", regime)
        assert ok is True, f"BTC should be allowed in {regime}"


def test_sol_excluded_in_every_regime():
    for regime in ("bull", "bear", "recovery", "unknown"):
        ok, reason = entry_allowed("SOL-USDT", regime)
        assert ok is False
        assert "excluded" in reason


# ------------------------------------------------------------- edge cases
def test_eth_allowed_only_in_gated_regimes():
    ok_bull, _ = entry_allowed("ETH-USDT", "bull")
    ok_rec, _ = entry_allowed("ETH-USDT", "recovery")
    assert ok_bull is True
    assert ok_rec is True


def test_eth_blocked_outside_gated_regimes():
    for regime in ("bear", "crash", "sideways", "blowoff", "unknown"):
        ok, reason = entry_allowed("ETH-USDT", regime)
        assert ok is False, f"ETH should be blocked in {regime}"
        assert "gated" in reason


def test_eth_regime_match_is_case_insensitive():
    ok, _ = entry_allowed("ETH-USDT", "BULL")
    assert ok is True


def test_agent_assets_whitelist_narrows_further():
    # Agent restricted to BTC only: ETH blocked even in a gated regime.
    ok, reason = entry_allowed("ETH-USDT", "bull", agent_assets=["BTC"])
    assert ok is False
    assert "not in agent assets" in reason


def test_agent_assets_whitelist_allows_listed_asset():
    ok, _ = entry_allowed("ETH-USDT", "bull", agent_assets=["BTC", "ETH"])
    assert ok is True


def test_empty_agent_assets_imposes_no_restriction():
    # None and [] both mean "no per-agent restriction".
    assert entry_allowed("BTC-USDT", "bull", agent_assets=None)[0] is True
    assert entry_allowed("BTC-USDT", "bull", agent_assets=[])[0] is True


def test_empty_symbol_is_blocked():
    ok, reason = entry_allowed("", "bull")
    assert ok is False
    assert "empty" in reason


def test_custom_config_overrides_default():
    # Flip the strategy: exclude BTC, gate nothing.
    cfg = {"core": ["ETH"], "regime_gated": {}, "excluded": ["BTC"]}
    assert entry_allowed("BTC-USDT", "bull", config=cfg)[0] is False
    assert entry_allowed("ETH-USDT", "bear", config=cfg)[0] is True
    assert entry_allowed("SOL-USDT", "bear", config=cfg)[0] is True  # not excluded here


def test_exclusion_takes_priority_over_agent_whitelist():
    # Even if the agent lists SOL, the global exclusion wins.
    ok, reason = entry_allowed("SOL-USDT", "bull", agent_assets=["SOL"])
    assert ok is False
    assert "excluded" in reason


# ------------------------------------------------------------- flag
def test_flag_default_off():
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("ASSET_SELECTION_ENABLED", None)
        assert asset_selection_enabled() is False


@pytest.mark.parametrize("val", ["true", "1", "yes", "on", "TRUE", "On"])
def test_flag_truthy_values(val):
    with mock.patch.dict(os.environ, {"ASSET_SELECTION_ENABLED": val}):
        assert asset_selection_enabled() is True


@pytest.mark.parametrize("val", ["false", "0", "no", "off", ""])
def test_flag_falsy_values(val):
    with mock.patch.dict(os.environ, {"ASSET_SELECTION_ENABLED": val}):
        assert asset_selection_enabled() is False


def test_default_config_matches_crucible_verdict():
    assert DEFAULT_CONFIG["core"] == ["BTC"]
    assert DEFAULT_CONFIG["excluded"] == ["SOL"]
    assert set(DEFAULT_CONFIG["regime_gated"]["ETH"]) == {"bull", "recovery"}


# ------------------------------------------------------------- gate stats
def test_gate_stats_counter_accumulates():
    reset_gate_stats()
    record_block("SOL-USDT", "excluded")
    record_block("SOL/USDT", "excluded")
    record_block("ETH-USDT", "gated")
    stats = get_gate_stats()
    assert stats["total_blocked"] == 3
    assert stats["by_asset"] == {"ETH": 1, "SOL": 2}  # normalized base asset


def test_gate_stats_reset():
    record_block("SOL-USDT", "excluded")
    reset_gate_stats()
    stats = get_gate_stats()
    assert stats["total_blocked"] == 0
    assert stats["by_asset"] == {}
