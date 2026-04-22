#!/usr/bin/env python3
"""
Backfill entry_indicators on backtest_trades_unified.

Why: every row in backtest_trades_unified has entry_indicators set to the
JSONB scalar `null` because Trades/Services/trade_service.py:251 has
fetch_indicators=False as the default (to avoid persist-time DB contention).
That leaves channel #1 discovery (and any other consumer) with no usable
indicator history on the 24M rows in the table.

This script walks the table in batches, looks up the indicator values from
enhanced_candles at each trade's entry_timestamp, and writes them back.

Pipeline (per batch):
  1. SELECT trade_id, symbol, timeframe, entry_timestamp FROM backtest_trades_unified
     WHERE entry_indicators IS NULL OR jsonb_typeof(entry_indicators) = 'null'
     ORDER BY entry_timestamp DESC, trade_id
     LIMIT :batch_size
  2. Group by (symbol, timeframe)
  3. For each group: SELECT <indicator columns> FROM enhanced_candles
     WHERE symbol = :sym AND timeframe = :tf
       AND time = ANY(:ts_list::timestamptz[])
  4. UPDATE backtest_trades_unified SET entry_indicators = :ind::jsonb
     WHERE trade_id = :tid
     (per row, in a single transaction per batch)

Idempotent: re-running picks up where it left off because the WHERE clause
filters out already-populated rows. Safe to kill + restart.

Usage:
    docker exec coinswarm-app-1 python -m Fast_Swarm.scripts.backfill_entry_indicators \\
        --batch-size 5000 --max-batches 0
        # max-batches 0 = unlimited

    # For a quick smoke test (don't use --apply, just print progress):
    docker exec coinswarm-app-1 python -m Fast_Swarm.scripts.backfill_entry_indicators \\
        --batch-size 100 --max-batches 1 --dry-run
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from Fast_Swarm.Database import async_session_maker

# Indicator columns to backfill from enhanced_candles. Matches the column
# set used by channel #1 (utilities/pattern_discovery.py) and channel #4
# (utilities/ml_pattern_discovery.py) so the discovery hit rate jumps from
# the current ~31% (which only has these for trades whose enriched candles
# happen to overlap) to as high as enrichment coverage allows.
INDICATOR_COLUMNS: tuple[str, ...] = (
    "rsi_7",
    "rsi_14",
    "rsi_21",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "bb_upper",
    "bb_lower",
    "bb_middle",
    "bb_pct",
    "bb_width",
    "atr_7",
    "atr_14",
    "natr_14",
    "stoch_k",
    "stoch_d",
    "stochrsi_k",
    "stochrsi_d",
    "adx_14",
    "plus_di",
    "minus_di",
    "obv",
    "volume_sma_20",
    "cmf_20",
    "mfi_14",
    "sma_20",
    "sma_50",
    "sma_200",
    "ema_9",
    "ema_12",
    "ema_21",
    "ema_26",
    "fear_greed_value",
    "regime_encoded",
)


async def backfill_one_batch(session: AsyncSession, batch_size: int, dry_run: bool = False) -> dict[str, int]:
    """
    Process one batch. Returns stats dict with counts.
    """
    # 1. Fetch a batch of trades that still need backfilling.
    select_sql = text(
        """
        SELECT trade_id, symbol, timeframe, entry_timestamp
        FROM backtest_trades_unified
        WHERE (entry_indicators IS NULL OR jsonb_typeof(entry_indicators) = 'null')
          AND entry_timestamp IS NOT NULL
          AND symbol IS NOT NULL
          AND timeframe IS NOT NULL
        ORDER BY entry_timestamp DESC, trade_id
        LIMIT :batch_size
        FOR UPDATE SKIP LOCKED
"""
    )
    result = await session.execute(select_sql, {"batch_size": batch_size})
    rows = result.fetchall()

    if not rows:
        return {"loaded": 0, "looked_up": 0, "updated": 0, "no_match": 0}

    # 2. Group lookups by (symbol, timeframe).
    by_pair: dict[tuple[str, str], list[tuple[str, float]]] = {}
    trade_by_key: dict[tuple[str, str, float], str] = {}  # (sym, tf, ts) -> trade_id
    for row in rows:
        trade_id = row[0]
        sym = row[1]
        tf = row[2]
        ts = row[3]
        if sym is None or tf is None or ts is None:
            continue
        ts_seconds = ts / 1000.0 if ts > 10_000_000_000 else float(ts)
        by_pair.setdefault((sym, tf), []).append((trade_id, ts_seconds))
        trade_by_key[(sym, tf, ts_seconds)] = trade_id

    # 3. Per-pair indicator lookup against enhanced_candles.
    col_list = ", ".join(INDICATOR_COLUMNS)
    indicator_lookup: dict[tuple[str, str, float], dict[str, Any]] = {}
    for (sym, tf), trade_list in by_pair.items():
        ts_unique = sorted({ts for _, ts in trade_list})
        try:
            cand_result = await session.execute(
                text(
                    f"""
                    SELECT
                        EXTRACT(EPOCH FROM time) AS ts,
                        {col_list}
                    FROM enhanced_candles
                    WHERE symbol = :sym
                      AND timeframe = :tf
                      AND time = ANY(
                          SELECT to_timestamp(unnest(CAST(:ts_list AS double precision[])))
                      )
                    """
                ),
                {"sym": sym, "tf": tf, "ts_list": ts_unique},
            )
            cand_rows = cand_result.fetchall()
        except Exception as e:
            print(f"  [warn] enhanced_candles lookup failed for {sym}/{tf}: {e}", flush=True)
            try:
                await session.rollback()
            except Exception:
                pass
            continue

        for cr in cand_rows:
            ts_seconds = float(cr[0])
            ind = {col: float(cr[i + 1]) if cr[i + 1] is not None else None for i, col in enumerate(INDICATOR_COLUMNS)}
            indicator_lookup[(sym, tf, ts_seconds)] = ind

    # 4. Apply updates.
    #
    # DR 2026-04-08: previously we only updated rows that found matching
    # enriched candles and left no-match rows as JSONB null. The cursor
    # SELECT then re-fetched the same no-match rows on every batch and the
    # script looped forever on the same head of the queue. Fix: write an
    # empty object `{}::jsonb` for no-match rows so they no longer satisfy
    # `jsonb_typeof(entry_indicators) = 'null'` and the cursor advances.
    # Discovery code already filters empty dicts (`if not indicators` at
    # pattern_discovery.py post-extraction), so empty-object rows are
    # treated identically to null for discovery purposes — but the cursor
    # makes progress.
    looked_up = len(indicator_lookup)
    updated = 0
    no_match = 0

    if not dry_run:
        update_sql = text(
            """
            UPDATE backtest_trades_unified
            SET entry_indicators = CAST(:ind AS jsonb)
            WHERE trade_id = :tid
            """
        )
        empty_obj_json = "{}"
        for (sym, tf), trade_list in by_pair.items():
            for trade_id, ts_seconds in trade_list:
                ind = indicator_lookup.get((sym, tf, ts_seconds))
                try:
                    if ind is None:
                        # Mark as "tried, no enrichment available" so the
                        # cursor advances. Empty object instead of null.
                        await session.execute(
                            update_sql,
                            {"ind": empty_obj_json, "tid": trade_id},
                        )
                        no_match += 1
                    else:
                        await session.execute(
                            update_sql,
                            {"ind": json.dumps(ind), "tid": trade_id},
                        )
                        updated += 1
                except Exception as e:
                    print(f"  [warn] update failed for {trade_id}: {e}", flush=True)
                    continue
        await session.commit()
    else:
        # Dry-run: count what we *would* update
        for (sym, tf), trade_list in by_pair.items():
            for _, ts_seconds in trade_list:
                if (sym, tf, ts_seconds) in indicator_lookup:
                    updated += 1
                else:
                    no_match += 1

    return {
        "loaded": len(rows),
        "looked_up": looked_up,
        "updated": updated,
        "no_match": no_match,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill entry_indicators on backtest_trades_unified")
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--max-batches", type=int, default=0, help="0 = unlimited")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=5,
        help="Print progress every N batches",
    )
    args = parser.parse_args()

    if args.dry_run:
        print("[backfill] DRY RUN — no updates will be persisted")
    else:
        print("[backfill] LIVE — updates will be persisted")
    print(f"[backfill] batch_size={args.batch_size}, max_batches={args.max_batches}")

    # Initial count for progress reporting
    async with async_session_maker() as session:
        count_result = await session.execute(
            text(
                """
                SELECT count(*) FROM backtest_trades_unified
                WHERE (entry_indicators IS NULL OR jsonb_typeof(entry_indicators) = 'null')
                  AND entry_timestamp IS NOT NULL
                  AND symbol IS NOT NULL
                  AND timeframe IS NOT NULL
                """
            )
        )
        initial_remaining = int(count_result.scalar_one())
    print(f"[backfill] {initial_remaining:,} rows still need backfilling at start")

    if initial_remaining == 0:
        print("[backfill] nothing to do — done")
        return

    total_loaded = 0
    total_updated = 0
    total_no_match = 0
    batch_num = 0
    started_at = time.time()

    while True:
        batch_num += 1
        if args.max_batches and batch_num > args.max_batches:
            print(f"[backfill] reached max_batches={args.max_batches}, stopping")
            break

        # Each batch in its own session so a single bad batch doesn't poison
        # the rest of the run.
        async with async_session_maker() as session:
            try:
                stats = await backfill_one_batch(session, args.batch_size, args.dry_run)
            except Exception as e:
                print(f"[backfill] batch {batch_num} failed: {e}", flush=True)
                await asyncio.sleep(1)
                continue

        total_loaded += stats["loaded"]
        total_updated += stats["updated"]
        total_no_match += stats["no_match"]

        if stats["loaded"] == 0:
            print(f"[backfill] no more rows to process — done after {batch_num - 1} batches")
            break

        if batch_num % args.progress_every == 0 or stats["loaded"] < args.batch_size:
            elapsed = time.time() - started_at
            rate = total_updated / elapsed if elapsed > 0 else 0
            remaining_estimate = max(0, initial_remaining - total_updated)
            eta_seconds = remaining_estimate / rate if rate > 0 else float("inf")
            print(
                f"[backfill] batch {batch_num}: loaded={stats['loaded']}, "
                f"updated={stats['updated']}, no_match={stats['no_match']} | "
                f"total_updated={total_updated:,}, rate={rate:.0f}/s, "
                f"eta={eta_seconds / 60:.1f}min",
                flush=True,
            )

    elapsed = time.time() - started_at
    print(
        f"[backfill] done. total_loaded={total_loaded:,}, "
        f"total_updated={total_updated:,}, total_no_match={total_no_match:,}, "
        f"elapsed={elapsed:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("[backfill] interrupted — safe to restart, idempotent", file=sys.stderr)
        sys.exit(130)
