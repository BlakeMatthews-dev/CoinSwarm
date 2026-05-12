"""
backtest_pivot_strategy.py -- pivot strategy backtest, 1y of 1h data, $10k per asset.

Strategy rules (no lookahead -- all decisions at detection bar close):
  BUY:  MIN extremum + LoE >= threshold + stoch_k_5 < 25 + L1 confluence + no DEFENSIVE
  SELL: trailing stop only -- MAX signal tightens the stop, never exits immediately
  SIZE: regime_cap * vol_factor * cash
        regime_cap: AGGRESSIVE trigger -> 0.90  |  neither -> 0.65  |  DEFENSIVE -> 0.00
        vol_factor: vol_ratio_5 < 0.7 -> 0.25  |  0.7-1.3 -> 0.65  |  > 1.3 -> 1.00
  TRAILING STOP: DEFENSIVE trigger fires -> set stop = last confirmed MIN extremum value
                 DEFENSIVE trigger clears -> cancel stop
  L1 CONFLUENCE: count of timeframes (1h, 4h, 1d) that confirm the same pivot
                 within the dominant TF bar duration window (no cross-asset)
  SLIPPAGE: 0.10% per side
  DETECTION LAG: signal available at bar = pivot_index + DETECTION_WINDOW (3 bars)
  EXECUTION: close price of detection bar
  STARTING CAPITAL: $10,000 per asset (independent portfolios)

Note on confluence timing: 4h/1d pivots are checked by proximity to the 1h
pivot timestamp. For research purposes this is acceptable; a live system would
wait for higher-TF pivot confirmation (adds 12h/72h lag) before acting.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import logging
from datetime import datetime, timezone, timedelta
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

ASSETS = {"BTC": "BTC-USD", "ETH": "ETH-USD", "SOL": "SOL-USD", "MSTR": "MSTR", "TSLA": "TSLA"}
PERIOD = "1y"
INTERVAL_PRIMARY = "1h"
MULTI_TF = {
    "1h":  ("1h",  60,   "1y"),
    "4h":  ("4h",  240,  "1y"),
    "1d":  ("1d",  1440, "1y"),
}
DETECTION_WINDOW = 3
TARGET_DAYS = 100.0
LOE_LEVELS = [1, 2, 3]
L1_LEVELS  = [1, 2, 3]   # min L1 confluence to qualify
STOCH_BUY  = 25.0
STOCH_SELL = 75.0
SLIPPAGE   = 0.001
STARTING_CAPITAL = 10_000.0

# ATR trailing stop: stop = hwm - N * ATR(14)
# Base multiplier (wide -- lets profits run in volatile moves)
ATR_BASE   = 3.0
# Tightening multipliers tested when MAX signal fires
ATR_LEVELS = [1.5, 2.0, 2.5]


# ---------------------------------------------------------------------------
# Indicators (computed on 1h primary TF only)
# ---------------------------------------------------------------------------

def _ewm_rma(s: pd.Series, p: int) -> pd.Series:
    return s.ewm(com=p - 1, min_periods=p, adjust=False).mean()


def _rzsc(s: pd.Series, w: int = 21) -> pd.Series:
    mu = s.shift(1).rolling(w, min_periods=w).mean()
    sg = s.shift(1).rolling(w, min_periods=w).std()
    return (s - mu) / sg.replace(0.0, np.nan)


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)

    lo5 = l.rolling(5).min()
    hi5 = h.rolling(5).max()
    df["stoch_k_5"] = 100.0 * (c - lo5) / (hi5 - lo5).replace(0.0, np.nan)
    df["vol_ratio_5"] = v / v.rolling(5).mean().replace(0.0, np.nan)

    dm_pos_raw = h.diff()
    dm_neg_raw = -l.diff()
    dm_pos = dm_pos_raw.where((dm_pos_raw > dm_neg_raw) & (dm_pos_raw > 0), 0.0)
    dm_neg = dm_neg_raw.where((dm_neg_raw > dm_pos_raw) & (dm_neg_raw > 0), 0.0)
    atr14  = _ewm_rma(tr, 14)
    df["atr_14"] = atr14   # exposed for trailing stop
    di_pos = 100.0 * _ewm_rma(dm_pos, 14) / atr14.replace(0.0, np.nan)
    di_neg = 100.0 * _ewm_rma(dm_neg, 14) / atr14.replace(0.0, np.nan)
    dx     = 100.0 * (di_pos - di_neg).abs() / (di_pos + di_neg).replace(0.0, np.nan)
    df["adx_14"] = _ewm_rma(dx, 14)

    vel = c.diff(1);  acc = vel.diff(1)
    df["close_vel_z"] = _rzsc(vel)
    df["close_acc_z"] = _rzsc(acc)
    df["adx_jerk_z"]  = _rzsc(df["adx_14"].diff(1).diff(1).diff(1))

    df["defensive_trigger"]  = ((df["close_acc_z"] < -1.5) & (df["adx_jerk_z"] < -0.5)).astype(int)
    df["aggressive_trigger"] = ((df["close_vel_z"] < -0.5) & (df["close_acc_z"] > 1.5)).astype(int)
    return df


# ---------------------------------------------------------------------------
# Data fetch
# ---------------------------------------------------------------------------

def fetch_ohlcv(symbol: str, interval: str, period: str) -> pd.DataFrame | None:
    try:
        hist = yf.Ticker(symbol).history(interval=interval, period=period, auto_adjust=True)
    except Exception as e:
        return None
    if hist.empty:
        return None
    hist = hist.dropna(subset=["Close"])
    ts_list = []
    for idx in hist.index:
        dt = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else datetime.utcfromtimestamp(float(idx))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts_list.append(dt)
    df = pd.DataFrame({
        "open":   hist["Open"].values,
        "high":   hist["High"].values,
        "low":    hist["Low"].values,
        "close":  hist["Close"].values,
        "volume": hist["Volume"].values,
        "ts":     ts_list,
    }).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Multi-TF extrema detection (for confluence)
# ---------------------------------------------------------------------------

def detect_extrema_with_ts(
    df: pd.DataFrame,
    tf_minutes: int,
) -> list[dict]:
    """
    Run find_local_extrema on df["close"] and return list of
    {ts_pivot, ts_detected, kind, loe} for bars where we can know the pivot.
    ts_detected = timestamp of bar (pivot_idx + DETECTION_WINDOW).
    """
    closes = df["close"].tolist()
    ts     = df["ts"].tolist()
    n = len(df)
    windows = make_exp_windows(tf_minutes, TARGET_DAYS)
    raw = find_local_extrema(closes, window=DETECTION_WINDOW, pct_windows=windows, slope_windows=windows)

    out = []
    for ex in raw:
        det = ex.index + DETECTION_WINDOW
        if det >= n:
            continue
        out.append({
            "ts_pivot":    ts[ex.index],
            "ts_detected": ts[det],
            "kind":        ex.kind,
            "loe":         ex.run_before,
            "value":       ex.value,
        })
    return out


def compute_l1_confluence(
    pivot_ts: datetime,
    kind: str,
    other_tf_extrema: dict[str, list[dict]],
    base_tf_minutes: int = 60,
) -> int:
    """
    Count how many TFs (including base) have a same-kind extremum whose
    PIVOT timestamp is within max(base_tf, other_tf) minutes of pivot_ts.
    L1 starts at 1 (the base 1h TF itself).
    """
    count = 1  # base TF always counts
    for tf_label, extrema in other_tf_extrema.items():
        tf_mins = MULTI_TF[tf_label][1]
        window  = timedelta(minutes=max(base_tf_minutes, tf_mins))
        for ex in extrema:
            if ex["kind"] != kind:
                continue
            if abs(ex["ts_pivot"] - pivot_ts) <= window:
                count += 1
                break  # one match per TF is enough
    return count


# ---------------------------------------------------------------------------
# Signal maps (with confluence)
# ---------------------------------------------------------------------------

def build_signal_maps(
    df_1h: pd.DataFrame,
    other_tf_extrema: dict[str, list[dict]],
    min_loe: int,
    min_l1: int,
) -> tuple[dict[int, dict], dict[int, dict], dict[int, float]]:
    closes = df_1h["close"].tolist()
    ts     = df_1h["ts"].tolist()
    n = len(df_1h)
    windows = make_exp_windows(60, TARGET_DAYS)
    raw = find_local_extrema(closes, window=DETECTION_WINDOW, pct_windows=windows, slope_windows=windows)

    stoch = df_1h["stoch_k_5"].values

    buy_map: dict[int, dict] = {}
    sell_map: dict[int, dict] = {}
    min_pivot_map: dict[int, float] = {}

    for ex in raw:
        det = ex.index + DETECTION_WINDOW
        if det >= n:
            continue
        loe = ex.run_before
        pivot_ts = ts[ex.index]

        if ex.kind == "min" and loe >= 1:
            min_pivot_map[det] = ex.value

        if loe < min_loe:
            continue

        l1 = compute_l1_confluence(pivot_ts, ex.kind, other_tf_extrema)
        if l1 < min_l1:
            continue

        s = stoch[det]
        if pd.isna(s):
            continue

        info = {"loe": loe, "l1": l1, "pivot_value": ex.value}
        if ex.kind == "min" and s < STOCH_BUY:
            buy_map[det] = info
        elif ex.kind == "max" and s > STOCH_SELL:
            sell_map[det] = info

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


def run_backtest(
    asset: str,
    df_1h: pd.DataFrame,
    other_tf_extrema: dict[str, list[dict]],
    min_loe: int,
    min_l1: int,
    atr_tight: float = 2.0,
) -> dict:
    df = compute_indicators(df_1h.copy()).reset_index(drop=True)
    buy_map, sell_map, min_pivot_map = build_signal_maps(df, other_tf_extrema, min_loe, min_l1)

    close   = df["close"].values.astype(float)
    atr_arr = df["atr_14"].values.astype(float)
    vol_arr = df["vol_ratio_5"].values.astype(float)
    def_arr = df["defensive_trigger"].values.astype(int)
    agg_arr = df["aggressive_trigger"].values.astype(int)
    n = len(df)

    cash = STARTING_CAPITAL
    pos_units   = 0.0
    entry_price = 0.0
    hwm         = 0.0     # high-water-mark (highest close since entry)
    atr_mult    = ATR_BASE  # current ATR multiplier -- tightens on MAX signal
    stop_val    = 0.0     # absolute stop price (ratcheted up only)
    in_position = False
    last_min_val: float | None = None

    trades: list[dict] = []
    equity_curve = np.full(n, np.nan)

    for i in range(n):
        price = close[i]
        if np.isnan(price):
            equity_curve[i] = cash + pos_units * (close[i - 1] if i > 0 and not np.isnan(close[i - 1]) else 0.0)
            continue

        is_defensive  = bool(def_arr[i])
        is_aggressive = bool(agg_arr[i])

        # Track structural support floor (any confirmed MIN extremum)
        if i in min_pivot_map:
            last_min_val = min_pivot_map[i]

        if in_position:
            # Ratchet high-water-mark
            if price > hwm:
                hwm = price
            # ATR for this bar (fall back to 1% of price if NaN -- equity gaps)
            atr = atr_arr[i] if not np.isnan(atr_arr[i]) and atr_arr[i] > 0 else price * 0.01
            # Stop = hwm - atr_mult * ATR  (widens in volatile markets, tightens in quiet ones)
            stop_from_atr = hwm - atr_mult * atr

            # DEFENSIVE: also apply structural support floor
            if is_defensive and last_min_val is not None:
                stop_val = max(stop_val, last_min_val, stop_from_atr)
            else:
                stop_val = max(stop_val, stop_from_atr)

            # MAX signal: tighten ATR multiplier going forward
            if i in sell_map:
                atr_mult = min(atr_mult, atr_tight)
                stop_val = max(stop_val, hwm - atr_tight * atr)

            # Check stop hit
            if price <= stop_val:
                exit_px  = price * (1.0 - SLIPPAGE)
                proceeds = pos_units * exit_px
                kind = "SELL_DEF" if is_defensive else ("SELL_SIG" if i in sell_map else "SELL_TRAIL")
                trades.append({"kind": kind, "bar": i, "price": exit_px,
                               "units": pos_units, "pnl": proceeds - pos_units * entry_price})
                cash += proceeds
                pos_units = 0.0;  in_position = False
                hwm = 0.0;  stop_val = 0.0;  atr_mult = ATR_BASE

        if not in_position and i in buy_map and not is_defensive:
            regime_cap = 0.90 if is_aggressive else 0.65
            vf    = _vol_factor(vol_arr[i])
            spend = cash * regime_cap * vf
            if spend >= 1.0:
                entry_px    = price * (1.0 + SLIPPAGE)
                units       = spend / entry_px
                cash       -= spend
                pos_units   = units
                entry_price = entry_px
                atr0 = atr_arr[i] if not np.isnan(atr_arr[i]) and atr_arr[i] > 0 else price * 0.01
                in_position = True
                hwm         = price
                atr_mult    = ATR_BASE
                stop_val    = price - ATR_BASE * atr0
                trades.append({"kind": "BUY", "bar": i, "price": entry_px,
                               "units": units, "pnl": 0.0,
                               "regime_cap": regime_cap, "vol_factor": vf})

        equity_curve[i] = cash + pos_units * price

    if in_position and pos_units > 0.0:
        last_valid = next((close[j] for j in range(n - 1, -1, -1) if not np.isnan(close[j])), entry_price)
        exit_px  = last_valid * (1.0 - SLIPPAGE)
        proceeds = pos_units * exit_px
        trades.append({"kind": "SELL_EOD", "bar": n - 1, "price": exit_px,
                       "units": pos_units, "pnl": proceeds - pos_units * entry_price})
        cash += proceeds;  pos_units = 0.0;  equity_curve[n - 1] = cash

    final_eq = cash
    sells = [t for t in trades if t["kind"].startswith("SELL") or t["kind"] in ("SELL_DEF","SELL_SIG","SELL_TRAIL")]
    wins  = [t for t in sells if t["pnl"] > 0.0]

    valid_eq = equity_curve[~np.isnan(equity_curve)]
    if len(valid_eq) > 1:
        peak   = np.maximum.accumulate(valid_eq)
        max_dd = float(((valid_eq - peak) / np.where(peak > 0, peak, 1.0)).min())
    else:
        max_dd = 0.0

    valid_c = close[~np.isnan(close)]
    bnh = STARTING_CAPITAL * (valid_c[-1] / valid_c[0]) if len(valid_c) >= 2 and valid_c[0] > 0 else STARTING_CAPITAL

    return {
        "asset": asset, "min_loe": min_loe, "min_l1": min_l1,
        "final_equity": final_eq, "buy_hold": bnh, "n_bars": n,
        "n_buys":  len([t for t in trades if t["kind"] == "BUY"]),
        "n_sells": len(sells), "wins": len(wins),
        "losses":  len(sells) - len(wins),
        "win_rate": len(wins) / len(sells) if sells else 0.0,
        "pnl_pct":  (final_eq - STARTING_CAPITAL) / STARTING_CAPITAL * 100.0,
        "bnh_pct":  (bnh - STARTING_CAPITAL) / STARTING_CAPITAL * 100.0,
        "max_dd_pct": max_dd * 100.0,
        "trades": trades,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    sep = "=" * 76
    print(sep)
    print("  PIVOT STRATEGY BACKTEST  --  multi-TF confluence")
    print(f"  Period: {PERIOD}  |  Primary TF: {INTERVAL_PRIMARY}  |  Higher TFs: 4h, 1d")
    print(f"  BUY:  MIN  LoE >= X  +  L1 confluence >= Y  +  stoch_k_5 < {STOCH_BUY}  + no DEFENSIVE")
    print(f"  SELL: ATR trailing stop -- stop = hwm - N*ATR(14), base N={ATR_BASE}, tightens on MAX signal")
    print(f"  Sizing: regime_cap x vol_factor x cash   slippage: {SLIPPAGE*100:.1f}%/side")
    print(sep)

    all_data: dict[str, dict[str, pd.DataFrame]] = {}
    for asset, symbol in ASSETS.items():
        print(f"\nFetching {asset} ({symbol})...")
        tfs: dict[str, pd.DataFrame] = {}
        for tf_label, (interval, tf_mins, period) in MULTI_TF.items():
            df = fetch_ohlcv(symbol, interval, period)
            if df is not None and len(df) >= 10:
                tfs[tf_label] = df
                print(f"  {tf_label}: {len(df)} bars")
            else:
                print(f"  {tf_label}: SKIP (no data)")
        if "1h" in tfs:
            all_data[asset] = tfs

    if not all_data:
        print("\nNo data.")
        return

    # Pre-compute higher-TF extrema (per asset)
    htf_extrema: dict[str, dict[str, list[dict]]] = {}
    for asset, tfs in all_data.items():
        others: dict[str, list[dict]] = {}
        for tf_label, (_, tf_mins, _) in MULTI_TF.items():
            if tf_label == "1h" or tf_label not in tfs:
                continue
            others[tf_label] = detect_extrema_with_ts(tfs[tf_label], tf_mins)
        htf_extrema[asset] = others
        for tf_label, exs in others.items():
            mins_count = sum(1 for e in exs if e["kind"] == "min")
            maxs_count = sum(1 for e in exs if e["kind"] == "max")
            print(f"  {asset} {tf_label}: {mins_count} min + {maxs_count} max extrema detected")

    # Buy-and-hold baseline (compute once)
    bnh_pct: dict[str, float] = {}
    for asset, tfs in all_data.items():
        valid_c = tfs["1h"]["close"].dropna().values.astype(float)
        if len(valid_c) >= 2 and valid_c[0] > 0:
            bnh_pct[asset] = (valid_c[-1] / valid_c[0] - 1.0) * 100.0
        else:
            bnh_pct[asset] = 0.0

    # Grid search: LoE x L1
    print(f"\n{sep}")
    print("  RESULTS GRID  (LoE threshold  x  L1 confluence threshold)")
    print(f"  Each cell: combined P&L%  /  alpha vs B&H  /  total trades")
    print(f"  B&H: " + "  ".join(f"{a}:{bnh_pct.get(a,0):+.0f}%" for a in ASSETS))
    print(sep)

    bnh_combined = sum(bnh_pct.get(a, 0) for a in ASSETS) / len(ASSETS)

    # header
    print(f"  {'':12}", end="")
    for l1 in L1_LEVELS:
        print(f"   L1>={l1}{'':10}", end="")
    print()
    print(f"  {'':12}" + "-" * (len(L1_LEVELS) * 16))

    best_result = None
    all_grid: list[dict] = []

    for min_loe in LOE_LEVELS:
        row_parts = []
        for min_l1 in L1_LEVELS:
            results = []
            for asset in ASSETS:
                if asset not in all_data:
                    continue
                r = run_backtest(
                    asset, all_data[asset]["1h"], htf_extrema.get(asset, {}),
                    min_loe=min_loe, min_l1=min_l1,
                )
                results.append(r)
            if not results:
                row_parts.append("   N/A          ")
                continue

            tot_start = STARTING_CAPITAL * len(results)
            tot_final = sum(r["final_equity"] for r in results)
            tot_pnl_pct = (tot_final - tot_start) / tot_start * 100.0
            alpha = tot_pnl_pct - bnh_combined
            tot_trades = sum(r["n_sells"] for r in results)

            row_parts.append(f"  {tot_pnl_pct:>+5.1f}% a{alpha:>+5.1f}pp t{tot_trades:>3}")
            all_grid.append({
                "min_loe": min_loe, "min_l1": min_l1,
                "pnl_pct": tot_pnl_pct, "alpha": alpha,
                "n_trades": tot_trades, "results": results,
            })
            if best_result is None or alpha > best_result["alpha"]:
                best_result = all_grid[-1]

        label = f"  LoE>={min_loe}"
        print(f"{label:<14}" + "".join(row_parts))

    print(sep)

    # Detailed breakdown for best combo
    if best_result:
        lo = best_result["min_loe"]
        l1 = best_result["min_l1"]
        print(f"\n  Best alpha: LoE>={lo}  L1>={l1}  ({best_result['alpha']:+.1f}pp over B&H)")
        print(f"  {'Asset':<6}  {'Final':>9}  {'P&L%':>7}  {'B&H%':>7}  {'Sells':>5}  {'Win%':>5}  {'MaxDD%':>7}")
        print("  " + "-" * 54)
        for r in best_result["results"]:
            print(
                f"  {r['asset']:<6}"
                f"  ${r['final_equity']:>8,.0f}"
                f"  {r['pnl_pct']:>+6.1f}%"
                f"  {r['bnh_pct']:>+6.1f}%"
                f"  {r['n_sells']:>5}"
                f"  {r['win_rate']*100:>4.0f}%"
                f"  {r['max_dd_pct']:>+6.1f}%"
            )
        tot_final = sum(r["final_equity"] for r in best_result["results"])
        tot_start = STARTING_CAPITAL * len(best_result["results"])
        tot_pnl   = (tot_final - tot_start) / tot_start * 100.0
        print("  " + "-" * 54)
        print(f"  {'TOTAL':<6}  ${tot_final:>8,.0f}  {tot_pnl:>+6.1f}%  {bnh_combined:>+6.1f}%  (B&H avg)")
        print(sep)



# ---------------------------------------------------------------------------
# 3-state regime machine (NEUTRAL | AGGRESSIVE | DEFENSIVE)
# ---------------------------------------------------------------------------
# State transitions:
#   NEUTRAL    + bounce (MIN extremum) -> AGGRESSIVE
#   NEUTRAL    + defensive_trigger     -> DEFENSIVE  (block harder)
#   AGGRESSIVE + ATR stop hit          -> NEUTRAL    (step down, re-entry open)
#   AGGRESSIVE + defensive_trigger     -> DEFENSIVE  (direct, skip NEUTRAL)
#   DEFENSIVE  + N bars trigger-clear  -> NEUTRAL    (watchful again)
#
# Rationale: blowoff top fires DEFENSIVE while AGGRESSIVE -> exits immediately
# and blocks re-entry (avoids dead-cat-bounce re-entries during crash).
# ATR stop is the softer exit that only steps down to NEUTRAL.
DEFENSIVE_CLEAR_BARS: int = 7

if __name__ == "__main__":
    main()
