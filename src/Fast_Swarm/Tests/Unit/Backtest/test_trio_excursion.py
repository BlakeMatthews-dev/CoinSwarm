"""
Unit tests for BTC-denominated MFE/MAE excursion tracking in TrioBacktestEngine,
including which excursion (favorable vs adverse) came FIRST.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from Fast_Swarm.local_agents.backtest.trio_engine import (
    Holding,
    TrioBacktestEngine,
    TrioPosition,
)


def approx(v):
    return pytest.approx(v, abs=1e-6)


def _engine():
    return TrioBacktestEngine(pattern_matcher=MagicMock(), patterns={})


def _bundle(eth_btc_close):
    # _to_btc(ETH, amount, bundle) uses bundle.eth_btc["close"].
    return SimpleNamespace(
        eth_btc={"close": eth_btc_close},
        sol_btc={"close": 0.01},
        btc_usd={"close": 50000.0},
        timestamp=0,
    )


def _eth_position(entry_eth_btc=0.05, amount=10.0):
    pos = TrioPosition(holding=Holding.ETH, amount=amount)
    pos.entry_btc_value = amount * entry_eth_btc  # BTC value at entry
    return pos


# ------------------------------------------------------------- favorable first
def test_favorable_excursion_recorded():
    eng = _engine()
    pos = _eth_position()  # entry value 0.5 BTC
    eng._update_excursion(pos, _bundle(0.055))  # +10%
    assert pos.mfe_btc_pct == approx(10.0)
    assert pos.mfe_bar == 1
    assert pos.mae_btc_pct == 0.0


def test_adverse_excursion_recorded():
    eng = _engine()
    pos = _eth_position()
    eng._update_excursion(pos, _bundle(0.045))  # -10%
    assert pos.mae_btc_pct == approx(-10.0)
    assert pos.mae_bar == 1


def test_mfe_first_when_favorable_precedes_adverse():
    eng = _engine()
    pos = _eth_position()
    eng._update_excursion(pos, _bundle(0.055))  # +10% at bar 1
    eng._update_excursion(pos, _bundle(0.045))  # -10% at bar 2
    mfe, mae, mfe_first = eng._excursion_snapshot(pos)
    assert mfe == approx(10.0)
    assert mae == approx(-10.0)
    assert mfe_first is True


def test_adverse_first_when_drawdown_precedes_peak():
    eng = _engine()
    pos = _eth_position()
    eng._update_excursion(pos, _bundle(0.045))  # -10% at bar 1
    eng._update_excursion(pos, _bundle(0.055))  # +10% at bar 2
    mfe, mae, mfe_first = eng._excursion_snapshot(pos)
    assert mfe == approx(10.0)
    assert mae == approx(-10.0)
    assert mfe_first is False  # adverse came first


def test_running_extremes_keep_first_bar():
    eng = _engine()
    pos = _eth_position()
    eng._update_excursion(pos, _bundle(0.055))  # +10% bar 1 -> mfe_bar=1
    eng._update_excursion(pos, _bundle(0.060))  # +20% bar 2 -> mfe updates, bar=2
    # The MFE magnitude grows, but it still occurred before any adverse move.
    eng._update_excursion(pos, _bundle(0.040))  # -20% bar 3
    mfe, mae, mfe_first = eng._excursion_snapshot(pos)
    assert mfe == approx(20.0)
    assert mae == approx(-20.0)
    assert mfe_first is True  # first favorable (bar 2) precedes first adverse (bar 3)


# ------------------------------------------------------------- guards
def test_usd_holding_is_noop():
    eng = _engine()
    pos = TrioPosition(holding=Holding.USD, amount=10000.0)
    eng._update_excursion(pos, _bundle(0.05))
    assert pos.bars_held == 0
    assert pos.mfe_bar == -1 and pos.mae_bar == -1


def test_no_entry_value_is_noop():
    eng = _engine()
    pos = TrioPosition(holding=Holding.ETH, amount=10.0)  # entry_btc_value=0
    eng._update_excursion(pos, _bundle(0.05))
    assert pos.bars_held == 0


def test_snapshot_default_when_no_excursion():
    eng = _engine()
    pos = _eth_position()
    mfe, mae, mfe_first = eng._excursion_snapshot(pos)
    assert mfe == approx(0.0) and mae == approx(0.0)
    assert mfe_first is True  # neutral default


def test_execute_trade_resets_tracking_for_new_holding():
    eng = _engine()
    pos = _eth_position()
    eng._update_excursion(pos, _bundle(0.055))  # build some excursion
    assert pos.mfe_bar == 1
    # Rotate ETH -> SOL via the cross pair; record should capture ETH's
    # excursion and reset tracking for the new SOL holding.
    bundle = _bundle(0.055)
    bundle.sol_eth = {"close": 0.1, "source": "synthetic"}

    # get_pair must return the SOL/ETH candle for the rotation.
    def get_pair(pair):
        return {"close": 0.1, "source": "synthetic"}

    bundle.get_pair = get_pair
    rec = eng._execute_trade(pos, bundle, "SOL/ETH", "entry", 1.0, None)
    assert rec.mfe_pct == approx(10.0)  # ETH's favorable excursion captured on the record
    assert pos.holding == Holding.SOL
    assert pos.mfe_bar == -1 and pos.bars_held == 0  # reset for new holding
