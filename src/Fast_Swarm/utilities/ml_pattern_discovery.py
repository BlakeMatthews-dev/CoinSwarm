"""
ML Pattern Discovery — Channel #4 of the discovery pipeline.

Generates patterns from empirical analysis of historical winner/loser trades.
Ported from the legacy local-utilities/compute_indicator_heatmap.py +
generators/primary/generate_data_driven_patterns.py pair, fused into a single
async service that talks to the live Fast_Swarm async session and
backtest_trades_unified + enhanced_candles tables.

Pipeline:
1. Sample winners and losers from backtest_trades_unified
2. Look up entry-time indicator values from enhanced_candles (the
   trade table's entry_indicators column is JSONB-null in the live DB —
   same constraint that motivated the channel-1 inline lookup)
3. Build a pandas DataFrame, one row per trade, columns = indicators + is_winner
4. Compute the "indicator heatmap":
   a. Per-indicator quintile effectiveness (which value bucket has the best
      win rate, how big is the spread)
   b. Pairwise affinity (median-split each indicator pair into HH/HL/LH/LL
      quadrants, find the quadrant with the highest win rate, keep pairs
      that beat baseline by a meaningful margin)
5. Convert the strongest signals into pattern definitions
6. INSERT with origin='ml_discovery'

Channel #4 vs Channel #1:
- Channel #1 (utilities/pattern_discovery.py) feeds top features to an LLM
  and asks it to write pattern definitions in prose-aware JSON.
- Channel #4 (this file) is purely statistical: it discovers patterns
  directly from the data without an LLM round trip. Faster, cheaper, more
  reproducible, but constrained to the templates here.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Any

# Heavy deps that are guaranteed in the runtime container per the Dockerfile.
import pandas as pd
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# ============================================================================
# Configuration
# ============================================================================

# Indicator columns we pull from enhanced_candles. These are the columns
# confirmed to exist in the live schema as of 2026-04-08, with all the
# raw-price columns (sma_*, ema_*) excluded because they need
# price-relative normalization that isn't worth the complexity here.
ML_DISCOVERY_INDICATORS: tuple[str, ...] = (
    "rsi_7",
    "rsi_14",
    "rsi_21",
    "macd_line",
    "macd_signal",
    "macd_histogram",
    "bb_pct",
    "atr_14",
    "adx_14",
    "plus_di",
    "minus_di",
    "stoch_k",
    "stoch_d",
    "cci_14",
    "cmf_20",
    "mfi_14",
    "fear_greed_value",
)

# Sample size cap. The legacy pipeline ran on ~40k trades; the live DB has
# ~2.6M winners + 23M losers, so we cap the sample to keep one cycle fast.
SAMPLE_TARGET = int(os.getenv("ML_DISCOVERY_SAMPLE", "20000"))

# Statistical floors. Anything below these is too noisy to keep.
# Note: thresholds are tuned for the BALANCED sample we draw
# (50/50 winners/losers via UNION ALL), where the baseline win rate sits
# near 0.5 and absolute spreads are smaller than they would be on the
# natural ~10% winner distribution. Legacy thresholds (15% / 8%) were
# calibrated against the natural distribution and are too tight here.
MIN_TRADES_TOTAL = 1000  # Need at least this much classified data
MIN_TRADES_PER_QUINTILE = 100  # Per-bucket min for quintile effectiveness
MIN_TRADES_PER_QUADRANT = 200  # Per-quadrant min for pairwise affinity
QUINTILE_SPREAD_THRESHOLD = 5.0  # % win-rate spread between best/worst quintile
AFFINITY_LIFT_THRESHOLD = 3.0  # % win-rate lift over baseline for pairwise

# How many patterns to generate per run.
MAX_SINGLE_PATTERNS = 30
MAX_AFFINITY_PATTERNS = 50


@dataclass
class MLDiscoveryResult:
    success: bool = False
    trades_loaded: int = 0
    winners: int = 0
    losers: int = 0
    indicators_used: int = 0
    single_patterns_generated: int = 0
    affinity_patterns_generated: int = 0
    patterns_inserted: int = 0
    duration_seconds: float = 0.0
    error: str | None = None
    sample_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "trades_loaded": self.trades_loaded,
            "winners": self.winners,
            "losers": self.losers,
            "indicators_used": self.indicators_used,
            "single_patterns_generated": self.single_patterns_generated,
            "affinity_patterns_generated": self.affinity_patterns_generated,
            "patterns_inserted": self.patterns_inserted,
            "duration_seconds": round(self.duration_seconds, 2),
            "error": self.error,
            "sample_signals": self.sample_signals[:10],
        }


# ============================================================================
# Service
# ============================================================================


class MLPatternDiscoveryService:
    """Statistical pattern discovery from winner/loser trade analysis."""

    async def run_discovery_cycle(self, session: AsyncSession) -> MLDiscoveryResult:
        import time

        start = time.time()
        result = MLDiscoveryResult()
        try:
            print("[MLDiscovery] === Starting ML pattern discovery cycle ===")

            df = await self._load_classified_trades(session)
            result.trades_loaded = len(df)
            if len(df) < MIN_TRADES_TOTAL:
                result.error = f"Not enough classified trades with indicators: {len(df)} < {MIN_TRADES_TOTAL}"
                print(f"[MLDiscovery] {result.error}")
                return result

            result.winners = int(df["is_winner"].sum())
            result.losers = int(len(df) - result.winners)
            print(f"[MLDiscovery] Loaded {len(df)} trades ({result.winners} winners, {result.losers} losers)")

            usable_inds = [
                c for c in ML_DISCOVERY_INDICATORS if c in df.columns and df[c].notna().sum() >= MIN_TRADES_TOTAL
            ]
            result.indicators_used = len(usable_inds)
            if len(usable_inds) < 4:
                result.error = f"Not enough usable indicators: {len(usable_inds)} < 4"
                print(f"[MLDiscovery] {result.error}")
                return result
            print(f"[MLDiscovery] Usable indicators: {len(usable_inds)}: {usable_inds}")

            quintile_effects = self._compute_quintile_effectiveness(df, usable_inds)
            print(f"[MLDiscovery] Computed quintile effects for {len(quintile_effects)} indicators")

            affinities = self._compute_pairwise_affinity(df, usable_inds)
            print(f"[MLDiscovery] Computed {len(affinities)} pairwise affinities above threshold")

            single_patterns = self._generate_single_indicator_patterns(quintile_effects)
            affinity_patterns = self._generate_affinity_patterns(affinities)
            result.single_patterns_generated = len(single_patterns)
            result.affinity_patterns_generated = len(affinity_patterns)

            all_patterns = single_patterns + affinity_patterns
            print(
                f"[MLDiscovery] Generated {result.single_patterns_generated} single + "
                f"{result.affinity_patterns_generated} affinity = {len(all_patterns)} patterns"
            )

            inserted = await self._persist_patterns(session, all_patterns)
            result.patterns_inserted = inserted
            result.sample_signals = [p["name"] for p in all_patterns[:10]]
            result.success = True

            print(f"[MLDiscovery] Inserted {inserted}/{len(all_patterns)} patterns")
        except Exception as e:
            import traceback

            result.error = f"{type(e).__name__}: {e}"
            print(f"[MLDiscovery] FAILED: {result.error}")
            traceback.print_exc()
            try:
                await session.rollback()
            except Exception:
                pass
        finally:
            result.duration_seconds = time.time() - start
            print(f"[MLDiscovery] === Cycle complete in {result.duration_seconds:.1f}s ===")
        return result

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    async def _load_classified_trades(self, session: AsyncSession) -> pd.DataFrame:
        """
        Pull a balanced sample of winners and losers, hydrate with indicators
        from enhanced_candles. Returns a DataFrame indexed by trade with
        columns = indicators + is_winner.
        """
        # Half winners, half losers — balanced classes give the heatmap
        # math more signal than the natural 10/90 split.
        per_class = SAMPLE_TARGET // 2

        result = await session.execute(
            text("""
                (SELECT symbol, timeframe, entry_timestamp, is_winner
                 FROM backtest_trades_unified
                 WHERE is_winner = TRUE
                   AND entry_timestamp IS NOT NULL
                   AND mfe_pct IS NOT NULL
                   AND mfe_pct != 0
                 ORDER BY random()
                 LIMIT :n)
                UNION ALL
                (SELECT symbol, timeframe, entry_timestamp, is_winner
                 FROM backtest_trades_unified
                 WHERE is_winner = FALSE
                   AND entry_timestamp IS NOT NULL
                   AND mfe_pct IS NOT NULL
                   AND mfe_pct != 0
                 ORDER BY random()
                 LIMIT :n)
            """),
            {"n": per_class},
        )
        rows = result.fetchall()
        if not rows:
            return pd.DataFrame()

        # Group by (symbol, timeframe) so we can issue one indicator query
        # per group with time = ANY(...). Same shape as channel-1's lookup.
        by_pair: dict[tuple[str, str], list[tuple[float, bool]]] = {}
        for r in rows:
            sym = r[0]
            tf = r[1]
            ts = r[2]
            wn = r[3]
            if sym is None or tf is None or ts is None:
                continue
            ts_seconds = ts / 1000.0 if ts > 10_000_000_000 else float(ts)
            by_pair.setdefault((sym, tf), []).append((ts_seconds, bool(wn)))

        col_list = ", ".join(ML_DISCOVERY_INDICATORS)
        records: list[dict[str, Any]] = []
        for (sym, tf), trade_list in by_pair.items():
            ts_unique = sorted({t for t, _ in trade_list})
            await session.execute(text("SAVEPOINT indicator_lookup"))
            try:
                q = await session.execute(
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
                cand_rows = q.fetchall()
                await session.execute(text("RELEASE SAVEPOINT indicator_lookup"))
            except Exception as e:
                await session.execute(text("ROLLBACK TO SAVEPOINT indicator_lookup"))
                print(f"[MLDiscovery] Indicator lookup failed for {sym}/{tf}: {e}")
                continue

            # Build a ts -> indicator dict map for this group
            by_ts: dict[float, dict[str, Any]] = {}
            for cr in cand_rows:
                ts_seconds = float(cr[0])
                by_ts[ts_seconds] = {col: cr[i + 1] for i, col in enumerate(ML_DISCOVERY_INDICATORS)}

            # Attach winner labels
            for ts_seconds, is_win in trade_list:
                ind = by_ts.get(ts_seconds)
                if not ind:
                    continue
                rec = dict(ind)
                rec["is_winner"] = 1 if is_win else 0
                records.append(rec)

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records)
        # Coerce indicator columns to float — psycopg returns Decimal/None
        for col in ML_DISCOVERY_INDICATORS:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        return df

    # ------------------------------------------------------------------
    # Heatmap math
    # ------------------------------------------------------------------

    def _compute_quintile_effectiveness(self, df: pd.DataFrame, indicators: list[str]) -> dict[str, dict[str, Any]]:
        """
        For each indicator, bucket values into quintiles, compute win rate per
        bucket, return the bucket with the best win rate plus its spread vs
        worst. Also return the actual numeric range for that bucket so the
        pattern generator can convert it into entry conditions.
        """
        out: dict[str, dict[str, Any]] = {}
        for col in indicators:
            valid = df[[col, "is_winner"]].dropna()
            if len(valid) < MIN_TRADES_PER_QUINTILE * 5:
                continue
            try:
                quintiles, bin_edges = pd.qcut(
                    valid[col],
                    5,
                    labels=["Q1", "Q2", "Q3", "Q4", "Q5"],
                    duplicates="drop",
                    retbins=True,
                )
            except ValueError:
                continue
            valid = valid.assign(bucket=quintiles.values)
            stats = (
                valid.groupby("bucket", observed=True)["is_winner"]
                .agg(["mean", "count"])
                .rename(columns={"mean": "win_rate", "count": "n"})
            )
            # Drop buckets that don't meet the per-bucket floor
            stats = stats[stats["n"] >= MIN_TRADES_PER_QUINTILE]
            if len(stats) < 2:
                continue
            best = stats["win_rate"].idxmax()
            worst = stats["win_rate"].idxmin()
            spread_pct = (stats.loc[best, "win_rate"] - stats.loc[worst, "win_rate"]) * 100
            if spread_pct < QUINTILE_SPREAD_THRESHOLD:
                continue
            # bin_edges has len(quintiles)+1 cut points; map best bucket to
            # numeric (low, high) range so the pattern generator can use them.
            bucket_idx = ["Q1", "Q2", "Q3", "Q4", "Q5"].index(str(best))
            low = float(bin_edges[bucket_idx])
            high = float(bin_edges[bucket_idx + 1])
            out[col] = {
                "best_bucket": str(best),
                "best_win_rate": float(stats.loc[best, "win_rate"]),
                "worst_win_rate": float(stats.loc[worst, "win_rate"]),
                "spread_pct": float(spread_pct),
                "low": low,
                "high": high,
                "n": int(stats.loc[best, "n"]),
            }
        return out

    def _compute_pairwise_affinity(self, df: pd.DataFrame, indicators: list[str]) -> list[dict[str, Any]]:
        """
        Pairwise affinity. For each (col1, col2), median-split both, compute
        win rate in each of the four quadrants (HH/HL/LH/LL), find the
        quadrant with the highest win rate. If lift over baseline beats the
        threshold, keep the pair. Returns list sorted by lift desc.
        """
        baseline_wr = float(df["is_winner"].mean())
        affinities: list[dict[str, Any]] = []
        for i, c1 in enumerate(indicators):
            for c2 in indicators[i + 1 :]:
                pair = df[[c1, c2, "is_winner"]].dropna()
                if len(pair) < MIN_TRADES_PER_QUADRANT * 4:
                    continue
                try:
                    m1 = float(pair[c1].median())
                    m2 = float(pair[c2].median())
                except Exception:
                    continue
                quadrants = {
                    "HH": pair[(pair[c1] >= m1) & (pair[c2] >= m2)],
                    "HL": pair[(pair[c1] >= m1) & (pair[c2] < m2)],
                    "LH": pair[(pair[c1] < m1) & (pair[c2] >= m2)],
                    "LL": pair[(pair[c1] < m1) & (pair[c2] < m2)],
                }
                best_q = None
                best_wr = -1.0
                best_n = 0
                for qname, qdf in quadrants.items():
                    if len(qdf) < MIN_TRADES_PER_QUADRANT:
                        continue
                    wr = float(qdf["is_winner"].mean())
                    if wr > best_wr:
                        best_wr = wr
                        best_q = qname
                        best_n = len(qdf)
                if best_q is None:
                    continue
                lift_pct = (best_wr - baseline_wr) * 100
                if lift_pct < AFFINITY_LIFT_THRESHOLD:
                    continue
                affinities.append(
                    {
                        "ind1": c1,
                        "ind2": c2,
                        "quadrant": best_q,
                        "best_win_rate": best_wr,
                        "baseline_win_rate": baseline_wr,
                        "lift_pct": lift_pct,
                        "n": best_n,
                        "median_1": m1,
                        "median_2": m2,
                    }
                )
        affinities.sort(key=lambda r: r["lift_pct"], reverse=True)
        return affinities

    # ------------------------------------------------------------------
    # Pattern generation
    # ------------------------------------------------------------------

    def _generate_single_indicator_patterns(self, quintile_effects: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """One pattern per indicator with strong quintile spread."""
        # Sort by spread desc, take top N
        sorted_inds = sorted(
            quintile_effects.items(),
            key=lambda kv: kv[1]["spread_pct"],
            reverse=True,
        )[:MAX_SINGLE_PATTERNS]

        patterns = []
        for col, stats in sorted_inds:
            entry_conditions = [
                {"indicator": col, "operator": ">=", "value": round(stats["low"], 4)},
                {"indicator": col, "operator": "<", "value": round(stats["high"], 4)},
            ]
            patterns.append(
                {
                    "pattern_id": f"ml_q_{col}_{uuid.uuid4().hex[:8]}",
                    "name": f"ML Single: {col} in {stats['best_bucket']}",
                    "origin": "ml_discovery",
                    "entry_conditions": entry_conditions,
                    "exit_conditions": [
                        {"type": "trailing_stop", "atr_multiplier": 2.0},
                    ],
                    "_meta": {
                        "method": "single_quintile",
                        "best_win_rate": round(stats["best_win_rate"], 4),
                        "spread_pct": round(stats["spread_pct"], 2),
                        "n": stats["n"],
                    },
                }
            )
        return patterns

    def _generate_affinity_patterns(self, affinities: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """One pattern per high-lift pairwise affinity."""
        patterns = []
        for aff in affinities[:MAX_AFFINITY_PATTERNS]:
            c1 = aff["ind1"]
            c2 = aff["ind2"]
            quad = aff["quadrant"]
            m1 = float(aff["median_1"])
            m2 = float(aff["median_2"])

            entry_conditions: list[dict[str, Any]] = []
            if quad[0] == "H":
                entry_conditions.append({"indicator": c1, "operator": ">=", "value": round(m1, 4)})
            else:
                entry_conditions.append({"indicator": c1, "operator": "<", "value": round(m1, 4)})
            if quad[1] == "H":
                entry_conditions.append({"indicator": c2, "operator": ">=", "value": round(m2, 4)})
            else:
                entry_conditions.append({"indicator": c2, "operator": "<", "value": round(m2, 4)})

            patterns.append(
                {
                    "pattern_id": f"ml_p_{c1}_{c2}_{quad}_{uuid.uuid4().hex[:6]}",
                    "name": f"ML Pair: {c1}+{c2} ({quad})",
                    "origin": "ml_discovery",
                    "entry_conditions": entry_conditions,
                    "exit_conditions": [
                        {"type": "trailing_stop", "atr_multiplier": 2.0},
                    ],
                    "_meta": {
                        "method": "pairwise_affinity",
                        "quadrant": quad,
                        "best_win_rate": round(aff["best_win_rate"], 4),
                        "lift_pct": round(aff["lift_pct"], 2),
                        "baseline_win_rate": round(aff["baseline_win_rate"], 4),
                        "n": aff["n"],
                    },
                }
            )
        return patterns

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    async def _persist_patterns(self, session: AsyncSession, patterns: list[dict[str, Any]]) -> int:
        """
        Insert patterns one at a time. Each insert is its own savepoint so a
        single failure (e.g. on-conflict no-op) doesn't poison the others.

        DR 2026-04-08: Step 13 dedup. ON CONFLICT now uses entry_hash
        (computed via canonical_pattern_hash) instead of pattern_id.
        Channel #4 generates ~50 patterns per cycle and many of them are
        the same statistical signal surfacing on a different random
        sample — without dedup the table would grow ~70K rows/month of
        duplicates.
        """
        import json

        from Fast_Swarm.utilities.pattern_hash import canonical_pattern_hash

        inserted = 0
        skipped_dup = 0
        for p in patterns:
            await session.execute(text("SAVEPOINT pattern_insert"))
            try:
                entry_conditions = p["entry_conditions"]
                exit_conditions = p["exit_conditions"]
                symbol = p.get("symbol")
                timeframe = p.get("timeframe")
                entry_hash = canonical_pattern_hash(entry_conditions, exit_conditions, symbol, timeframe)

                result = await session.execute(
                    text(
                        """
                        INSERT INTO patterns (
                            pattern_id, name, origin, is_active, status,
                            entry_conditions, exit_conditions,
                            symbol, timeframe,
                            total_runs, exit_strategy,
                            entry_hash,
                            created_at, updated_at
                        ) VALUES (
                            :pid, :name, :origin, TRUE, 'untested',
                            CAST(:entry AS JSONB), CAST(:exit AS JSONB),
                            :symbol, :timeframe,
                            0, 'scaled_out',
                            :entry_hash,
                            NOW(), NOW()
                        )
                        ON CONFLICT (entry_hash) DO NOTHING
                        RETURNING pattern_id
                        """
                    ),
                    {
                        "pid": p["pattern_id"],
                        "name": p["name"],
                        "origin": p["origin"],
                        "entry": json.dumps(entry_conditions),
                        "exit": json.dumps(exit_conditions),
                        "symbol": symbol,
                        "timeframe": timeframe,
                        "entry_hash": entry_hash,
                    },
                )
                await session.commit()
                if result.rowcount and result.rowcount > 0:
                    inserted += 1
                else:
                    skipped_dup += 1
                await session.execute(text("RELEASE SAVEPOINT pattern_insert"))
            except Exception as e:
                await session.execute(text("ROLLBACK TO SAVEPOINT pattern_insert"))
                print(f"[MLDiscovery] Insert failed for {p['name']}: {e}")
        if skipped_dup:
            print(f"[MLDiscovery] Dedup: {skipped_dup} duplicates skipped")
        return inserted
