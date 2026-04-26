"""
Overnight historical backfill driver.

Pipeline (per zip, one at a time — keeps intermediate storage bounded):
  1. Abort if free disk on pgdata volume drops below FREE_DISK_FLOOR_GB.
  2. Skip if enhanced_candles already has coverage for this symbol+month.
  3. Import zip ticks -> exchange_ticks via the downloader's stream importer.
  4. Aggregate ticks -> enhanced_candles for this month via docker exec into
     the app container (needs Fast_Swarm.Database to resolve).
  5. Truncate just this (symbol, month) range from exchange_ticks to keep it
     bounded. enhanced_candles is the permanent artifact; ticks are
     intermediate and can always be re-imported from the zips.

Phases (driven by --phase):
  priority  - zips matching PRIORITY_MONTHS (regime-interesting, newest-first).
  rest      - remaining zips on disk, oldest-first (fills history to launch).
  all       - priority then rest in one run (default for overnight).

Resume is automatic: step 2 skips already-covered month-symbols, step 3's
stream_import_trades has an already_imported() gate, step 4 uses
ON CONFLICT DO NOTHING, step 5 is idempotent.

Run from host (zips are on host):
  POSTGRES_PORT=5440 python3 \\
    src/Fast_Swarm/scripts/overnight_history_backfill.py \\
    --phase all --log /mnt/data3/data2-backup/fast_swarm/logs/backfill.log
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

HERE = Path(__file__).resolve()
SRC = HERE.parents[2]
sys.path.insert(0, str(SRC))

from Fast_Swarm.scripts.binance_tick_downloader import (
    PRIORITY_MONTHS,
    SYMBOLS,
    get_db_connection,
    stream_import_trades,
)

ZIPS_DIR = Path("/mnt/data3/data2-backup/fast_swarm/data/binance_trades")
PGDATA_PATH = Path("/vmpool")
APP_CONTAINER = "coinswarm-app-1"

FREE_DISK_FLOOR_GB = 50
CANDLE_COVERAGE_FLOOR = 20_000

TICK_TO_ENHANCED_SYM = {
    "BTCUSDT": "BTC",
    "ETHUSDT": "ETH",
    "SOLUSDT": "SOL",
    "XRPUSDT": "XRP",
    "DOGEUSDT": "DOGE",
    "LINKUSDT": "LINK",
    "BNBUSDT": "BNB",
    "ADAUSDT": "ADA",
    "AVAXUSDT": "AVAX",
    "DOTUSDT": "DOT",
    "TRXUSDT": "TRX",
}

# Symbols whose raw ticks we KEEP in exchange_ticks (post-aggregation) so they
# can be used for tick-level backtesting later. 2026-04-22: user chose
# BTC/ETH/SOL as the tick-retention set. exchange_ticks is now a TimescaleDB
# hypertable with a 7-day compression policy, so kept ticks compress ~16x
# once the chunk ages out. All other symbols keep only the aggregated
# candles in enhanced_candles (ticks truncated after aggregation).
TICK_KEEPER_SYMBOLS = {"BTCUSDT", "ETHUSDT", "SOLUSDT"}

LOG = sys.stdout


def log(msg: str) -> None:
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, file=LOG, flush=True)


def free_gb(path: Path) -> float:
    return shutil.disk_usage(path).free / (1024**3)


def parse_zip_name(zip_path: Path) -> tuple[str, int, int] | None:
    parts = zip_path.stem.split("-")
    if len(parts) < 4:
        return None
    try:
        return parts[0], int(parts[2]), int(parts[3])
    except ValueError:
        return None


def is_priority(binance_sym: str, year: int, month: int) -> bool:
    return str(year) in PRIORITY_MONTHS and f"{month:02d}" in PRIORITY_MONTHS[str(year)]


def month_bounds(year: int, month: int) -> tuple[datetime, datetime]:
    start = datetime(year, month, 1, tzinfo=UTC)
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=UTC)
    else:
        end = datetime(year, month + 1, 1, tzinfo=UTC)
    return start, end


def already_covered(conn, binance_sym: str, year: int, month: int) -> bool:
    enh_sym = TICK_TO_ENHANCED_SYM.get(binance_sym)
    if not enh_sym:
        return True
    start, end = month_bounds(year, month)
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT count(*) FROM enhanced_candles
            WHERE exchange='binance' AND symbol=%s AND timeframe='1m'
              AND time >= %s AND time < %s
            """,
            (enh_sym, start, end),
        )
        (cnt,) = cur.fetchone()
    return cnt >= CANDLE_COVERAGE_FLOOR


def ticks_already_present(conn, binance_sym: str, year: int, month: int, floor: int = 100_000) -> int:
    """How many binance-native ticks for (symbol, month) are already in exchange_ticks.

    Returns the count. Used to skip re-ingest when a previous run's aggregation
    failed (OOM, crash) and left ticks sitting in exchange_ticks that just need
    aggregation, not re-import. Avoids both wasted CPU and any duplicate-key
    risk on the COPY."""
    start, end = month_bounds(year, month)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT count(*) FROM exchange_ticks WHERE exchange='binance' AND symbol=%s AND time >= %s AND time < %s",
            (binance_sym, start, end),
        )
        (cnt,) = cur.fetchone()
    return cnt


AGGREGATOR_HOST = str(Path(__file__).resolve().parent / "aggregate_ticks_to_candles.py")
# Run aggregator from HOST (not via docker exec) — the 4G app-container
# memory ceiling kept OOM-killing the aggregator process and taking the
# whole container down with `restart: unless-stopped` cascades. Host has
# 72+GB free; indicator_calculation_service imports cleanly; postgres is
# reachable at localhost:5440.
REPO_SRC = str(Path(__file__).resolve().parents[2])


TARGET_CHUNK_TICKS = 2_000_000  # used when FORCE_DAILY_CHUNKS is False
FORCE_DAILY_CHUNKS = True  # 2026-04-22: forcing chunk_days=1 always after
# multiple OOMs at various (supposedly safe) chunk sizes. Root cause seems
# to be that the app container's 4G memory ceiling is shared with the live
# FastAPI app + orchestrator loops + sqlalchemy caches, so the real budget
# for the aggregator subprocess fluctuates. Daily chunks cap worst-case tick
# count per invocation below what any single day of any symbol has ever hit
# (BTC peak trading day ~3M ticks; most alts much less). Overhead cost is
# ~2s of docker-exec startup × 31 per month = ~60s of overhead per month,
# acceptable for stability.


def aggregate_month(binance_sym: str, year: int, month: int, inserted_ticks: int = 0) -> bool:
    """Aggregate a month in adaptive-size chunks.

    The aggregator loads the whole time-range's ticks into a pandas
    DataFrame (aggregate_ticks_to_candles.py:149-159) before resampling.
    Chunk size is derived from the ingested tick count so each invocation
    loads ~TARGET_CHUNK_TICKS rows (5.7M was observed to fit in the app
    container's 4G limit; 17.8M OOM-killed exit 137). ON CONFLICT DO
    NOTHING makes adjacent chunks idempotent at bucket boundaries.
    """
    from datetime import timedelta

    month_start, month_end = month_bounds(year, month)
    days_in_month = (month_end - month_start).days

    if FORCE_DAILY_CHUNKS:
        chunk_days = 1
    elif inserted_ticks <= 0:
        # Fallback for months where we already had ticks sitting from a prior
        # aborted run: no inserted_ticks signal, so use conservative 3-day chunks.
        chunk_days = 3
    else:
        target_chunks = max(1, (inserted_ticks + TARGET_CHUNK_TICKS - 1) // TARGET_CHUNK_TICKS)
        chunk_days = max(1, days_in_month // target_chunks)

    chunks: list[tuple[datetime, datetime]] = []
    cur = month_start
    while cur < month_end:
        nxt = min(cur + timedelta(days=chunk_days), month_end)
        chunks.append((cur, nxt))
        cur = nxt

    projected_per_chunk = inserted_ticks // len(chunks) if chunks and inserted_ticks else 0
    log(
        f"  aggregate: {binance_sym} {year}-{month:02d} in {len(chunks)} chunks of {chunk_days}d "
        f"(~{projected_per_chunk:,} ticks/chunk) [host-exec]"
    )
    all_ok = True
    host_env = {
        **os.environ,
        "PYTHONPATH": REPO_SRC,
        "POSTGRES_HOST": os.environ.get("POSTGRES_HOST", "localhost"),
        "POSTGRES_PORT": os.environ.get("POSTGRES_PORT", "5440"),
    }
    for i, (s, e) in enumerate(chunks, 1):
        start_s = s.strftime("%Y-%m-%d %H:%M:%S+00")
        end_s = e.strftime("%Y-%m-%d %H:%M:%S+00")
        cmd = [
            sys.executable,
            "-u",
            AGGREGATOR_HOST,
            "--start",
            start_s,
            "--end",
            end_s,
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800, env=host_env)
        if r.returncode != 0:
            log(f"  chunk {i}/{len(chunks)} [{start_s} -> {end_s}] FAILED ({r.returncode}): {r.stderr[-400:]}")
            all_ok = False
            continue
        # Extract only the target symbol's summary line to keep log compact
        target_key = f"binance:{binance_sym}"
        for ln in r.stdout.splitlines():
            if target_key in ln and "ticks" in ln:
                log(f"    chunk {i}/{len(chunks)}: {ln.strip()}")
                break
        else:
            log(f"    chunk {i}/{len(chunks)}: completed (no {target_key} line found)")
    return all_ok


def truncate_month_ticks(conn, tick_symbol: str, year: int, month: int) -> int:
    """Truncate ticks by the symbol they were actually inserted under.
    tick_symbol must match what stream_import_trades wrote (Binance-native
    like 'ADAUSDT', NOT the 'ADA-USD' alias in SYMBOLS map)."""
    start, end = month_bounds(year, month)
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM exchange_ticks WHERE exchange='binance' AND symbol=%s AND time >= %s AND time < %s",
            (tick_symbol, start, end),
        )
        deleted = cur.rowcount
    conn.commit()
    return deleted


def order_zips(all_zips: list[Path], phase: str) -> list[Path]:
    parsed = [(z, parse_zip_name(z)) for z in all_zips]
    parsed = [(z, p) for z, p in parsed if p is not None and p[0] in SYMBOLS and p[0] in TICK_TO_ENHANCED_SYM]
    if phase == "priority":
        parsed = [(z, p) for z, p in parsed if is_priority(*p)]
        parsed.sort(key=lambda x: (x[1][1], x[1][2]), reverse=True)
    elif phase == "rest":
        parsed = [(z, p) for z, p in parsed if not is_priority(*p)]
        parsed.sort(key=lambda x: (x[1][1], x[1][2]))
    else:
        pri = [(z, p) for z, p in parsed if is_priority(*p)]
        rest = [(z, p) for z, p in parsed if not is_priority(*p)]
        pri.sort(key=lambda x: (x[1][1], x[1][2]), reverse=True)
        rest.sort(key=lambda x: (x[1][1], x[1][2]))
        parsed = pri + rest
    return [z for z, _ in parsed]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", choices=["priority", "rest", "all"], default="all")
    ap.add_argument("--log", type=str, default=None)
    ap.add_argument("--limit", type=int, default=0, help="stop after N zips (0 = unlimited)")
    ap.add_argument("--no-truncate", action="store_true", help="keep ticks after aggregation (disk-risky)")
    args = ap.parse_args()

    global LOG
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        LOG = open(args.log, "a", buffering=1)

    log("=" * 70)
    log(f"overnight_history_backfill start | phase={args.phase} limit={args.limit}")
    log(f"zips_dir={ZIPS_DIR} pgdata_free={free_gb(PGDATA_PATH):.1f}GB")

    if not ZIPS_DIR.exists():
        log(f"ABORT: zips dir not found: {ZIPS_DIR}")
        return 2

    # Aggregator now runs from host (not docker exec) — no container sync needed.
    log(f"aggregator will run from host python ({sys.executable}) with PYTHONPATH={REPO_SRC}")

    all_zips = sorted(ZIPS_DIR.glob("*.zip"))
    ordered = order_zips(all_zips, args.phase)
    log(f"selected {len(ordered)} zips for phase={args.phase} (of {len(all_zips)} on disk)")

    conn = get_db_connection()
    # autocommit: each aggregate_month subprocess call takes minutes; with
    # autocommit=False, the driver's conn stays "idle in transaction" while
    # waiting and Postgres terminates it via IdleInTransactionSessionTimeout
    # (killed the run after BTC 2024-03 aggregation — candles landed fine,
    # truncate was lost to the connection drop). autocommit=True makes every
    # statement its own transaction, so the conn is never idle-in-tx.
    conn.autocommit = True

    done = 0
    skipped = 0
    failed = 0
    total = len(ordered) if not args.limit else min(args.limit, len(ordered))

    for i, zip_path in enumerate(ordered):
        if args.limit and i >= args.limit:
            break
        parsed = parse_zip_name(zip_path)
        if not parsed:
            continue
        binance_sym, year, month = parsed

        fg = free_gb(PGDATA_PATH)
        if fg < FREE_DISK_FLOOR_GB:
            log(f"ABORT: free disk {fg:.1f}GB < floor {FREE_DISK_FLOOR_GB}GB — stopping to protect pgdata")
            break

        prefix = f"[{i + 1}/{total}]"
        tag = f"{binance_sym} {year}-{month:02d}"
        is_keeper = binance_sym in TICK_KEEPER_SYMBOLS

        # For non-keeper symbols, if candles already cover this month we can skip
        # entirely. For keeper symbols we still want to ingest the raw ticks
        # even if candles exist (so tick-level backtesting has the data later),
        # so we only skip the keeper path when BOTH candles AND ticks are present.
        if not is_keeper and already_covered(conn, binance_sym, year, month):
            log(f"{prefix} {tag}: SKIP (already in enhanced_candles 1m, non-keeper)")
            skipped += 1
            continue
        if (
            is_keeper
            and already_covered(conn, binance_sym, year, month)
            and ticks_already_present(conn, binance_sym, year, month) > 0
        ):
            log(f"{prefix} {tag}: SKIP (keeper: candles + ticks both already present)")
            skipped += 1
            continue

        if binance_sym not in SYMBOLS:
            log(f"{prefix} {tag}: SKIP unknown binance symbol")
            skipped += 1
            continue

        # If a previous run ingested ticks for this (symbol, month) but the
        # aggregate failed (e.g. OOM), skip re-ingest and go straight to the
        # aggregator — the ticks are already there.
        pre_existing = ticks_already_present(conn, binance_sym, year, month)
        if pre_existing > 0:
            log(f"{prefix} {tag}: {pre_existing:,} ticks already in exchange_ticks from prior run — skipping ingest")
            inserted = pre_existing
        else:
            t0 = time.time()
            log(f"{prefix} {tag}: importing {zip_path.name} ({zip_path.stat().st_size / 1024 / 1024:.1f} MB) ...")
            try:
                # Insert under Binance-native symbol (ADAUSDT, not ADA-USD) so
                # the aggregator's TICK_TO_ENHANCED map matches.
                # stream_import_trades takes `our_symbol` as an opaque string
                # and writes it verbatim.
                inserted = stream_import_trades(conn, zip_path, binance_sym, chunk_size=200_000)
                log(f"  ingested {inserted:,} ticks in {time.time() - t0:.0f}s")
            except Exception as e:
                log(f"  ingest FAILED: {type(e).__name__}: {e}")
                try:
                    conn.rollback()
                except Exception:
                    pass
                failed += 1
                continue

        if inserted == 0:
            log("  WARN zero ticks inserted — aggregator would no-op, continuing")

        ok = aggregate_month(binance_sym, year, month, inserted_ticks=inserted)
        if not ok:
            log("  aggregate failed; leaving ticks in place for retry")
            failed += 1
            continue

        if is_keeper:
            # KEEP ticks for BTC/ETH/SOL. The hypertable's 7-day compression
            # policy will compress these chunks once they age out (~16x ratio
            # on measured workload). Available for tick-level backtests.
            log(f"  keeper: {binance_sym} ticks retained (compression policy will run when chunk ages >7d)")
        elif not args.no_truncate:
            deleted = truncate_month_ticks(conn, binance_sym, year, month)
            log(f"  truncated {deleted:,} ticks from exchange_ticks (pgdata_free={free_gb(PGDATA_PATH):.1f}GB)")
            if deleted == 0 and inserted > 0:
                log("  WARN truncate deleted 0 rows after a non-empty ingest — symbol key mismatch?")

        done += 1
        if done % 5 == 0:
            log(f"progress: done={done} skipped={skipped} failed={failed} free={free_gb(PGDATA_PATH):.1f}GB")

    conn.close()
    log(f"DONE | done={done} skipped={skipped} failed={failed}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
