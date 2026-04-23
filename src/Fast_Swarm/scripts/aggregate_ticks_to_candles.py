"""
DR 2026-04-06: Retroactive tick -> enhanced_candles aggregator.

Architecturally what the system *should* be doing for streamed symbols:
walk exchange_ticks (which we already paid for via WebSocket), aggregate
1m / 5m / 15m / 1h / 4h / 1d OHLCV, compute indicators with the same
calculate_indicators() function the live path uses, and upsert into
enhanced_candles. ON CONFLICT DO NOTHING so we never overwrite the rows
the REST backfill already produced — we just fill any gaps it missed.

Run inside the container:
    docker cp /tmp/aggregate_ticks_to_candles.py coinswarm-app-1:/tmp/
    docker exec -e PYTHONPATH=/app/src:/app coinswarm-app-1 \
        python /tmp/aggregate_ticks_to_candles.py \
        --start "2026-04-02 12:00:00+00" --end "2026-04-06 23:00:00+00"
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import text

# Map (exchange_ticks.exchange, exchange_ticks.symbol) ->
#     (enhanced_candles.exchange, enhanced_candles.symbol)
#
# Expanded 2026-04-21 for historical backfill from Binance Data Vision zips.
# Only pairs where enhanced_candles already has a (binance, <bare>) row are
# included, so we never introduce a silent new (exchange, symbol) combo.
# Cross pairs (ETHBTC, SOLBTC, SOLETH) and TON (no DB analogue) are skipped.
TICK_TO_ENHANCED = {
    ("binance", "BTCUSDT"): ("binance", "BTC"),
    ("binance", "ETHUSDT"): ("binance", "ETH"),
    ("binance", "SOLUSDT"): ("binance", "SOL"),
    ("binance", "XRPUSDT"): ("binance", "XRP"),
    ("binance", "DOGEUSDT"): ("binance", "DOGE"),
    ("binance", "LINKUSDT"): ("binance", "LINK"),
    ("binance", "BNBUSDT"): ("binance", "BNB"),
    ("binance", "ADAUSDT"): ("binance", "ADA"),
    ("binance", "AVAXUSDT"): ("binance", "AVAX"),
    ("binance", "DOTUSDT"): ("binance", "DOT"),
    ("binance", "TRXUSDT"): ("binance", "TRX"),
}

TIMEFRAMES = [
    ("1m", "1min"),
    ("5m", "5min"),
    ("15m", "15min"),
    ("1h", "1h"),
    ("4h", "4h"),
    ("1d", "1D"),
]


def aggregate_ticks(ticks_df: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Resample raw ticks to OHLCV at the given pandas freq."""
    if ticks_df.empty:
        return pd.DataFrame()
    df = ticks_df.set_index("time").sort_index()
    o = df["price"].resample(freq).first()
    h = df["price"].resample(freq).max()
    l_ = df["price"].resample(freq).min()
    c = df["price"].resample(freq).last()
    v = df["size"].resample(freq).sum()
    out = pd.DataFrame({"open": o, "high": h, "low": l_, "close": c, "volume": v}).dropna(how="any")
    out = out.reset_index()
    return out


def enrich(df: pd.DataFrame, db_indicator_cols: set[str]):
    """Run the full calculate_indicators and rename via canonical PANDAS_TA_TO_DB.

    Returns (df_renamed, list_of_indicator_cols_to_persist).
    """
    if df.empty or len(df) < 20:
        return df, []
    from Fast_Swarm.Infrastructure.Services.indicator_calculation_service import calculate_indicators
    from Fast_Swarm.scripts.enrich_missing_indicators import PANDAS_TA_TO_DB

    enriched = calculate_indicators(df.copy(), verbose=False)
    rename_map = {k: v for k, v in PANDAS_TA_TO_DB.items() if k in enriched.columns}
    enriched = enriched.rename(columns=rename_map)

    # Lower-case any straggler columns so a "MACDh_12_26_9_lowercase" still loses
    # to the explicit mapping above where applicable.
    final_indicators = [c for c in rename_map.values() if c in db_indicator_cols]

    # volume_sma_20 is computed by hand in the live path
    if "volume" in enriched.columns and "volume_sma_20" in db_indicator_cols:
        enriched["volume_sma_20"] = enriched["volume"].rolling(20).mean()
        final_indicators.append("volume_sma_20")

    return enriched, final_indicators


async def get_db_columns(session) -> set[str]:
    result = await session.execute(
        text("SELECT column_name FROM information_schema.columns WHERE table_name='enhanced_candles'")
    )
    return {r[0] for r in result.fetchall()}


async def upsert(
    session, df: pd.DataFrame, exchange: str, symbol: str, timeframe: str, ind_cols: list[str]
) -> tuple[int, int]:
    """Insert rows with ON CONFLICT DO NOTHING. Returns (attempted, inserted)."""
    if df.empty:
        return (0, 0)

    base_cols = ["time", "exchange", "symbol", "timeframe", "open", "high", "low", "close", "volume"]
    cols = base_cols + ind_cols
    col_sql = ", ".join(f'"{c}"' for c in cols)
    placeholders = ", ".join(f":{c}" for c in cols)
    stmt = text(
        f"INSERT INTO enhanced_candles ({col_sql}) VALUES ({placeholders}) "
        f'ON CONFLICT ("time", exchange, symbol, timeframe) DO NOTHING'
    )

    inserted = 0
    attempted = 0
    for _, row in df.iterrows():
        attempted += 1
        params = {"exchange": exchange, "symbol": symbol, "timeframe": timeframe}
        params["time"] = row["time"].to_pydatetime() if hasattr(row["time"], "to_pydatetime") else row["time"]
        for c in ["open", "high", "low", "close", "volume"]:
            v = row[c]
            params[c] = float(v) if pd.notna(v) else None
        for c in ind_cols:
            v = row[c] if c in row.index else None
            params[c] = float(v) if v is not None and pd.notna(v) else None
        result = await session.execute(stmt, params)
        if getattr(result, "rowcount", 0) and result.rowcount > 0:
            inserted += 1

    await session.commit()
    return (attempted, inserted)


async def process_pair(
    start: datetime, end: datetime, tick_ex: str, tick_sym: str, enh_ex: str, enh_sym: str, db_cols: set[str]
) -> dict:
    from Fast_Swarm.Database import async_session_maker

    print(f"\n=== {tick_ex}:{tick_sym} -> {enh_ex}:{enh_sym} ===")
    async with async_session_maker() as session:
        result = await session.execute(
            text(
                "SELECT time, price, size FROM exchange_ticks "
                "WHERE exchange = :ex AND symbol = :sym "
                "  AND time >= :start AND time < :end "
                "ORDER BY time"
            ),
            {"ex": tick_ex, "sym": tick_sym, "start": start, "end": end},
        )
        rows = result.fetchall()

    if not rows:
        print("  no ticks in range")
        return {"ticks": 0}

    print(f"  ticks loaded: {len(rows):,}")
    ticks_df = pd.DataFrame(rows, columns=["time", "price", "size"])
    ticks_df["time"] = pd.to_datetime(ticks_df["time"], utc=True)
    ticks_df["price"] = ticks_df["price"].astype(float)
    ticks_df["size"] = ticks_df["size"].astype(float)

    summary = {"ticks": len(rows), "by_tf": {}}

    for tf, freq in TIMEFRAMES:
        agg = aggregate_ticks(ticks_df, freq)
        if agg.empty:
            print(f"  {tf:>3}: 0 candles")
            continue
        enriched, ind_cols = enrich(agg, db_cols)
        async with async_session_maker() as session:
            attempted, inserted = await upsert(session, enriched, enh_ex, enh_sym, tf, ind_cols)
        summary["by_tf"][tf] = {"attempted": attempted, "inserted": inserted, "indicators": len(ind_cols)}
        print(
            f"  {tf:>3}: {len(agg):>5} candles built, {inserted:>5} inserted "
            f"({attempted - inserted} already present), {len(ind_cols)} indicator cols"
        )

    return summary


async def main(start_str: str, end_str: str):
    start = datetime.fromisoformat(start_str.replace(" ", "T"))
    end = datetime.fromisoformat(end_str.replace(" ", "T"))
    if start.tzinfo is None:
        start = start.replace(tzinfo=UTC)
    if end.tzinfo is None:
        end = end.replace(tzinfo=UTC)

    print(f"Aggregating ticks {start} -> {end}")

    from Fast_Swarm.Database import async_session_maker

    async with async_session_maker() as session:
        db_cols = await get_db_columns(session)
    print(f"enhanced_candles has {len(db_cols)} columns")

    overall = {}
    for (tick_ex, tick_sym), (enh_ex, enh_sym) in TICK_TO_ENHANCED.items():
        try:
            overall[f"{tick_ex}:{tick_sym}"] = await process_pair(
                start, end, tick_ex, tick_sym, enh_ex, enh_sym, db_cols
            )
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            overall[f"{tick_ex}:{tick_sym}"] = {"error": f"{type(e).__name__}: {e}"}

    print("\n=== SUMMARY ===")
    for pair, info in overall.items():
        print(f"  {pair}: {info}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", required=True, help='ISO timestamp e.g. "2026-04-02 12:00:00+00"')
    parser.add_argument("--end", required=True, help='ISO timestamp e.g. "2026-04-06 23:00:00+00"')
    args = parser.parse_args()
    sys.path.insert(0, "/app/src")
    asyncio.run(main(args.start, args.end))
