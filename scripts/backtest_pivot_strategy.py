"""
backtest_pivot_strategy.py -- pivot strategy backtest, 1y of 1h data, $10k per asset.

Strategy rules (no lookahead -- all decisions at detection bar close):
  BUY:  MIN extremum (LoE >= 2) + stoch_k_5 < 25 + DEFENSIVE trigger OFF
  SELL: MAX extremum (LoE >= 2) + stoch_k_5 > 75  OR  trailing stop hit
  SIZE: regime_cap * vol_factor * cash
        regime_cap: AGGRESSIVE trigger -> 0.90  |  neither -> 0.65  |  DEFENSIVE -> 0.00
        vol_factor: vol_ratio_5 < 0.7 -> 0.25  |  0.7-1.3 -> 0.65  |  > 1.3 -> 1.00
  TRAILING STOP: DEFENSIVE trigger fires -> set stop = last confirmed MIN extremum value
                 DEFENSIVE trigger clears -> cancel stop
  SLIPPAGE: 0.10% per side (applied at execution)
  DETECTION LAG: signal available at bar = pivot_index + DETECTION_WINDOW (3 bars)
  EXECUTION: close price of detection bar
  STARTING CAPITAL: $10,000 per asset (independent portfolios)
"""

from __future__ import annotations

import importlib.util
import sys
import types
import logging
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
logging.basicConfig(level=logging.WARNING)


def _load_module(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_le = _load_module(
    "Fast_Swarm.utilities.local_extrema",
    SRC_ROOT / "Fast_Swarm" / "utilities" / "local_extrema.py",
)
make_exp_windows = _le.make_exp_windows
find_local_extrema = _le.find_local_extrema

try:
    import yfinance as yf
except ImportError:
    sys.exit("pip install yfinance")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

ASSETS = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD"}
PERIOD = "1y"
INTERVAL = "1h"
TF_MINUTES = 60
DETECTION_WINDOW = 3
TARGET_DAYS = 100.0
MIN_LOE_LEVELS = [1, 2, 3]   # test multiple LoE thresholds
DEFAULT_MIN_LOE = 2
STOCH_BUY_THRESHOLD = 25.0
STOCH_SELL_THRESHOLD = 75.0
SLIPPAGE = 0.001   # 0.1% per side
STARTING_CAPITAL = 10_000.0


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def _ewm_rma(s: pd.Series, p: int) -> pd.Series:
    return s.ewm(com=p - 1, min_periods=p, adjust=False).mean()


def _rzsc(s: pd.Series, w: int = 21) -> pd.Series:
    mu = s.shift(1).rolling(w, min_periods=w).mean()
    sg = s.shift(1).rolling(w, min_periods=w).std()
    return (s - mu) / sg.replace(0.0, np.nan)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]

    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)

    lo5 = l.rolling(5).min()
    hi5 = h.rolling(5).max()
    rng5 = (hi5 - lo5).replace(0.0, np.nan)
    df["stoch_k_5"] = 100.0 * (c - lo5) / rng5

    vol_ma5 = v.rolling(5).mean()
    df["vol_ratio_5"] = v / vol_ma5.replace(0.0, np.nan)

    dm_pos_raw = h.diff()
    dm_neg_raw = -l.diff()
    dm_pos = dm_pos_raw.where((dm_pos_raw > dm_neg_raw) & (dm_pos_raw > 0), 0.0)
    dm_neg = dm_neg_raw.where((dm_neg_raw > dm_pos_raw) & (dm_neg_raw > 0), 0.0)
    atr14 = _ewm_rma(tr, 14)
    di_pos = 100.0 * _ewm_rma(dm_pos, 14) / atr14.replace(0.0, np.nan)
    di_neg = 100.0 * _ewm_rma(dm_neg, 14) / atr14.replace(0.0, np.nan)
    dx = 100.0 * (di_pos - di_neg).abs() / (di_pos + di_neg).replace(0.0, np.nan)
    df["adx_14"] = _ewm_rma(dx, 14)

    vel = c.diff(1)
    acc = vel.diff(1)
    df["close_vel_z"] = _rzsc(vel)
    df["close_acc_z"] = _rzsc(acc)

    adx_vel  = df["adx_14"].diff(1)
    adx_acc  = adx_vel.diff(1)
    adx_jerk = adx_acc.diff(1)
    df["adx_jerk_z"] = _rzsc(adx_jerk)

    df["defensive_trigger"] = (
        (df["close_acc_z"] < -1.5) & (df["adx_jerk_z"] < -0.5)
    ).astype(int)
    df["aggressive_trigger"] = (
        (df["close_vel_z"] < -0.5) & (df["close_acc_z"] > 1.5)
    ).astype(int)

    return df


# ---------------------------------------------------------------------------
# Data fetch
# ---------------------------------------------------------------------------

def fetch_ohlcv(symbol: str) -> pd.DataFrame | None:
    try:
        hist = yf.Ticker(symbol).history(interval=INTERVAL, period=PERIOD, auto_adjust=True)
    except Exception as e:
        print(f"  ERROR: {e}")
        return None
    if hist.empty:
        return None
    hist = hist.dropna(subset=["Close"])
    df = pd.DataFrame({
        "open":   hist["Open"].values,
        "high":   hist["High"].values,
        "low":    hist["Low"].values,
        "close":  hist["Close"].values,
        "volume": hist["Volume"].values,
    }).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Signal maps
# ---------------------------------------------------------------------------

def build_signal_maps(
    df: pd.DataFrame,
    min_loe: int = DEFAULT_MIN_LOE,
) -> tuple[dict[int, dict], dict[int, dict], dict[int, float]]:
    """
    Returns:
      buy_map:       detection_idx -> {loe, pivot_value}
      sell_map:      detection_idx -> {loe, pivot_value}
      min_pivot_map: detection_idx -> pivot_value  (ALL MIN LoE>=1, for stop tracking)
    """
    closes = df["close"].tolist()
    windows = make_exp_windows(TF_MINUTES, TARGET_DAYS)
    raw = find_local_extrema(
        closes,
        window=DETECTION_WINDOW,
        pct_windows=windows,
        slope_windows=windows,
    )

    stoch = df["stoch_k_5"].values
    n = len(df)

    buy_map: dict[int, dict] = {}
    sell_map: dict[int, dict] = {}
    min_pivot_map: dict[int, float] = {}

    for ex in raw:
        det = ex.index + DETECTION_WINDOW
        if det >= n:
            continue
        loe = ex.run_before
        if ex.kind == "min" and loe >= 1:
            min_pivot_map[det] = ex.value
        if loe < min_loe:
            continue
        s = stoch[det]
        if pd.isna(s):
            continue
        if ex.kind == "min" and s < STOCH_BUY_THRESHOLD:
            buy_map[det] = {"loe": loe, "pivot_value": ex.value}
        elif ex.kind == "max" and s > STOCH_SELL_THRESHOLD:
            sell_map[det] = {"loe": loe, "pivot_value": ex.value}

    return buy_map, sell_map, min_pivot_map


# ---------------------------------------------------------------------------
# Backtest engine
# ---------------------------------------------------------------------------

def _vol_factor(vr: float) -> float:
    if pd.isna(vr) or vr < 0.7:
        return 0.25
    if vr <= 1.3:
        return 0.65
    return 1.00


def run_backtest(asset: str, df: pd.DataFrame, min_loe: int = DEFAULT_MIN_LOE) -> dict:
    df = compute_indicators(df.copy()).reset_index(drop=True)
    buy_map, sell_map, min_pivot_map = build_signal_maps(df, min_loe=min_loe)

    close    = df["close"].values.astype(float)
    vol_arr  = df["vol_ratio_5"].values.astype(float)
    def_arr  = df["defensive_trigger"].values.astype(int)
    agg_arr  = df["aggressive_trigger"].values.astype(int)
    n = len(df)

    cash        = STARTING_CAPITAL
    pos_units   = 0.0
    entry_price = 0.0
    trailing_stop: float | None = None
    last_min_val: float | None  = None

    trades: list[dict] = []
    equity_curve = np.full(n, np.nan)

    for i in range(n):
        price = close[i]
        if np.isnan(price):
            equity_curve[i] = cash + pos_units * (close[i - 1] if i > 0 and not np.isnan(close[i - 1]) else 0.0)
            continue

        is_defensive = bool(def_arr[i])
        is_aggressive = bool(agg_arr[i])

        # Update MIN pivot tracker (for trailing stop floor)
        if i in min_pivot_map:
            last_min_val = min_pivot_map[i]

        # Set / cancel trailing stop based on regime
        if is_defensive and pos_units > 0.0 and trailing_stop is None and last_min_val is not None:
            trailing_stop = last_min_val
        if not is_defensive and trailing_stop is not None:
            trailing_stop = None

        # -- exits evaluated before entries --
        exited = False

        if trailing_stop is not None and pos_units > 0.0 and price <= trailing_stop:
            exit_px  = price * (1.0 - SLIPPAGE)
            proceeds = pos_units * exit_px
            trades.append({
                "kind": "SELL_STOP", "bar": i, "price": exit_px,
                "units": pos_units, "pnl": proceeds - pos_units * entry_price,
            })
            cash += proceeds
            pos_units = 0.0
            trailing_stop = None
            exited = True

        if not exited and i in sell_map and pos_units > 0.0:
            exit_px  = price * (1.0 - SLIPPAGE)
            proceeds = pos_units * exit_px
            trades.append({
                "kind": "SELL_SIGNAL", "bar": i, "price": exit_px,
                "units": pos_units, "pnl": proceeds - pos_units * entry_price,
            })
            cash += proceeds
            pos_units = 0.0
            trailing_stop = None
            exited = True

        # -- entry --
        if i in buy_map and pos_units == 0.0 and not is_defensive:
            regime_cap = 0.90 if is_aggressive else 0.65
            vf    = _vol_factor(vol_arr[i])
            spend = cash * regime_cap * vf
            if spend >= 1.0:
                entry_px  = price * (1.0 + SLIPPAGE)
                units     = spend / entry_px
                cash     -= spend
                pos_units  = units
                entry_price = entry_px
                trailing_stop = None
                trades.append({
                    "kind": "BUY", "bar": i, "price": entry_px,
                    "units": units, "pnl": 0.0,
                    "regime_cap": regime_cap, "vol_factor": vf,
                })

        equity_curve[i] = cash + pos_units * price

    # close any open position at period end
    if pos_units > 0.0:
        last_valid = next((close[j] for j in range(n - 1, -1, -1) if not np.isnan(close[j])), entry_price)
        exit_px  = last_valid * (1.0 - SLIPPAGE)
        proceeds = pos_units * exit_px
        trades.append({
            "kind": "SELL_EOD", "bar": n - 1, "price": exit_px,
            "units": pos_units, "pnl": proceeds - pos_units * entry_price,
        })
        cash += proceeds
        pos_units = 0.0
        equity_curve[n - 1] = cash

    final_eq = cash

    sells = [t for t in trades if t["kind"].startswith("SELL")]
    wins  = [t for t in sells if t["pnl"] > 0.0]

    valid_eq = equity_curve[~np.isnan(equity_curve)]
    if len(valid_eq) > 1:
        peak   = np.maximum.accumulate(valid_eq)
        denom  = np.where(peak > 0, peak, 1.0)
        max_dd = float(((valid_eq - peak) / denom).min())
    else:
        max_dd = 0.0

    valid_c = close[~np.isnan(close)]
    bnh = STARTING_CAPITAL * (valid_c[-1] / valid_c[0]) if len(valid_c) >= 2 and valid_c[0] > 0 else STARTING_CAPITAL

    return {
        "asset":       asset,
        "min_loe":     min_loe,
        "final_equity": final_eq,
        "buy_hold":    bnh,
        "n_bars":      n,
        "n_buys":      len([t for t in trades if t["kind"] == "BUY"]),
        "n_sells":     len(sells),
        "wins":        len(wins),
        "losses":      len(sells) - len(wins),
        "win_rate":    len(wins) / len(sells) if sells else 0.0,
        "pnl":         final_eq - STARTING_CAPITAL,
        "pnl_pct":     (final_eq - STARTING_CAPITAL) / STARTING_CAPITAL * 100.0,
        "bnh_pct":     (bnh - STARTING_CAPITAL) / STARTING_CAPITAL * 100.0,
        "max_dd_pct":  max_dd * 100.0,
        "trades":      trades,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _print_results(results: list[dict], label: str) -> None:
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"  {label}")
    print(sep)
    hdr = f"  {'Asset':<6}  {'Start':>9}  {'Final':>9}  {'P&L%':>7}  {'B&H%':>7}  {'Trades':>6}  {'Win%':>5}  {'MaxDD%':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    tot_start = STARTING_CAPITAL * len(results)
    tot_final = sum(r["final_equity"] for r in results)
    tot_bnh   = sum(r["buy_hold"]    for r in results)

    for r in results:
        print(
            f"  {r['asset']:<6}"
            f"  ${STARTING_CAPITAL:>8,.0f}"
            f"  ${r['final_equity']:>8,.0f}"
            f"  {r['pnl_pct']:>+6.1f}%"
            f"  {r['bnh_pct']:>+6.1f}%"
            f"  {r['n_sells']:>6}"
            f"  {r['win_rate']*100:>4.0f}%"
            f"  {r['max_dd_pct']:>+6.1f}%"
        )

    print("  " + "-" * (len(hdr) - 2))
    tot_pnl_pct = (tot_final - tot_start) / tot_start * 100.0 if tot_start > 0 else 0.0
    tot_bnh_pct = (tot_bnh   - tot_start) / tot_start * 100.0 if tot_start > 0 else 0.0
    alpha = tot_pnl_pct - tot_bnh_pct
    print(
        f"  {'TOTAL':<6}"
        f"  ${tot_start:>8,.0f}"
        f"  ${tot_final:>8,.0f}"
        f"  {tot_pnl_pct:>+6.1f}%"
        f"  {tot_bnh_pct:>+6.1f}%"
        f"          alpha: {alpha:+.1f}pp"
    )


def main() -> None:
    sep = "=" * 72
    print(sep)
    print("  PIVOT STRATEGY BACKTEST")
    print(f"  Period: {PERIOD}  |  TF: {INTERVAL}  |  Detection lag: {DETECTION_WINDOW} bars")
    print(f"  BUY:  MIN LoE + stoch_k_5 < {STOCH_BUY_THRESHOLD}  + no DEFENSIVE")
    print(f"  SELL: MAX LoE + stoch_k_5 > {STOCH_SELL_THRESHOLD}  OR  trailing stop")
    print(f"  Sizing: regime_cap x vol_factor x cash   slippage: {SLIPPAGE*100:.1f}%/side")
    print(f"  Testing LoE thresholds: {MIN_LOE_LEVELS}")
    print(sep)

    # Fetch all assets once
    asset_data: dict[str, pd.DataFrame] = {}
    for asset, symbol in ASSETS.items():
        print(f"\nFetching {asset} ({symbol})...")
        df = fetch_ohlcv(symbol)
        if df is None or len(df) < 100:
            print(f"  SKIP -- insufficient data")
            continue
        print(f"  {len(df)} bars loaded")
        asset_data[asset] = df

    if not asset_data:
        print("\nNo data -- check network / yfinance.")
        return

    # Run each LoE threshold independently
    for min_loe in MIN_LOE_LEVELS:
        results = []
        for asset, df in asset_data.items():
            r = run_backtest(asset, df, min_loe=min_loe)
            buy_n  = r["n_buys"]
            sig_n  = len([t for t in r["trades"] if t["kind"] == "SELL_SIGNAL"])
            stop_n = len([t for t in r["trades"] if t["kind"] == "SELL_STOP"])
            eod_n  = len([t for t in r["trades"] if t["kind"] == "SELL_EOD"])
            print(f"  LoE>={min_loe}  {asset}:  buys={buy_n}  exits=sig:{sig_n} stop:{stop_n} eod:{eod_n}  win={r['win_rate']*100:.0f}%")
            results.append(r)
        _print_results(results, f"LoE >= {min_loe}  (stoch {STOCH_BUY_THRESHOLD}/{STOCH_SELL_THRESHOLD}  slippage {SLIPPAGE*100:.1f}%)")

    print(f"\n{sep}")


if __name__ == "__main__":
    main()
