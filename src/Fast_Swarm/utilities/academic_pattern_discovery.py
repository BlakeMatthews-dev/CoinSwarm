"""
Academic Pattern Discovery — Channel #3.

Generates trading patterns from a curated catalog of well-documented academic
research, published trading strategies, and market anomalies — each with a
peer-reviewed citation.

Unlike Channel #1 (LLM chaos) and Channel #4 (statistical heatmap), Channel #3
is **deterministic and hypothesis-driven**: every pattern is sourced from a
specific paper or canonical TA reference. The role of evolution is to validate
WHICH of these published anomalies actually work on crypto data.

Ported from `legacy/coinswarm-1/local-utilities/generators/academic/
academic_pattern_generator.py` (DR 2026-04-08). Changes from legacy:

  - Dropped sqlite3 + the `AcademicSource` / `AcademicPattern` dataclass
    wrappers — the live system stores everything as plain dicts in JSONB.
  - Inlined the catalog as a Python literal (no separate JSON file).
  - Replaced the `random.uniform` exit variation with a deterministic
    cycle so re-runs are reproducible (the entry_hash dedup catches
    actual duplicates instead of relying on the catalog cycler).
  - Wired into the live PG via the same canonical_pattern_hash +
    ON CONFLICT (entry_hash) DO NOTHING insert path used by channels #1
    and #4.

Catalog scope (this initial port covers a curated subset, not the full 22
base patterns from legacy — that's a follow-up):

  - **Calendar anomalies**: monday_effect, weekend_effect_crypto,
    turn_of_month, january_effect, end_of_quarter, hour_of_day
  - **Technical (Wilder/Bollinger/Appel/Lane)**: rsi_oversold,
    rsi_overbought, bollinger_mean_reversion, macd_crossover,
    golden_cross, adx_trend_strength, stochastic_oversold
  - **Crypto-specific**: btc_halving_cycle, funding_rate, weekend_liquidity

Total: 16 base patterns × 1-3 variants each = ~30 unique pattern definitions.
The expand_count parameter cycles through them with deterministic exit
variation, defaulting to 30 patterns per discovery cycle.

Indicator names follow the legacy convention (e.g. `rsi`, `macdCross`,
`isMonday`). The live `local_agents/backtest/pattern_matcher.py` resolves
these via INDICATOR_ALIASES → real `enhanced_candles` columns. Patterns
referencing indicators that don't exist will gracefully match=False and
get culled — same behavior as the phantom-indicator patterns surfaced in
Step 4.5.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

# ============================================================================
# Catalog: 16 base patterns × ~2 variants = ~30 unique definitions
# ============================================================================

ACADEMIC_PATTERNS: dict[str, dict[str, dict[str, Any]]] = {
    # ------------------------------------------------------------------------
    # Calendar anomalies
    # ------------------------------------------------------------------------
    "calendar": {
        "monday_effect": {
            "source": "French (1980), Stock Returns and the Weekend Effect",
            "hypothesis": "Monday returns are systematically lower than other days",
            "variants": [
                {
                    "name": "Monday Avoidance",
                    "conditions": [
                        {"indicator": "isMonday", "operator": "==", "value": 0},
                        {"indicator": "dayOfWeek", "operator": "in", "value": [1, 2, 3, 4]},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 8.0, "max_hold_periods": 96},
                    "tags": ["TIME", "CAL_ANOMALY"],
                },
                {
                    "name": "Monday Contrarian",
                    "conditions": [
                        {"indicator": "isMonday", "operator": "==", "value": 1},
                        {"indicator": "hourOfDay", "operator": "between", "value": [14, 18]},
                    ],
                    "exit": {"stop_loss_pct": -3.0, "take_profit_pct": 6.0, "max_hold_periods": 24},
                    "tags": ["TIME", "CAL_ANOMALY", "CONTRARIAN"],
                },
            ],
        },
        "weekend_effect_crypto": {
            "source": "Caporale & Plastun (2019), Day of the Week in Crypto",
            "hypothesis": "Crypto has positive weekend/Monday returns unlike equities",
            "variants": [
                {
                    "name": "Crypto Weekend Premium",
                    "conditions": [
                        {"indicator": "isWeekend", "operator": "==", "value": 1},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 10.0, "max_hold_periods": 48},
                    "tags": ["TIME", "CRYPTO_SPECIFIC"],
                },
                {
                    "name": "Crypto Monday Momentum",
                    "conditions": [
                        {"indicator": "isMonday", "operator": "==", "value": 1},
                        {"indicator": "hourOfDay", "operator": "between", "value": [0, 8]},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 8.0, "max_hold_periods": 72},
                    "tags": ["TIME", "CRYPTO_SPECIFIC", "MOM"],
                },
            ],
        },
        "turn_of_month": {
            "source": "Ariel (1987), A Monthly Effect in Stock Returns",
            "hypothesis": "Returns are higher at turn of month",
            "variants": [
                {
                    "name": "Turn of Month Long",
                    "conditions": [
                        {"indicator": "dayOfMonth", "operator": "in", "value": [1, 2, 3, 28, 29, 30, 31]},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 8.0, "max_hold_periods": 96},
                    "tags": ["TIME", "CAL_ANOMALY"],
                },
            ],
        },
        "january_effect": {
            "source": "Rozeff & Kinney (1976), Capital Market Seasonality",
            "hypothesis": "January returns are systematically higher",
            "variants": [
                {
                    "name": "January Long",
                    "conditions": [
                        {"indicator": "month", "operator": "==", "value": 1},
                    ],
                    "exit": {"stop_loss_pct": -6.0, "take_profit_pct": 15.0, "max_hold_periods": 336},
                    "tags": ["TIME", "CAL_ANOMALY"],
                },
            ],
        },
        "end_of_quarter": {
            "source": "Carhart et al (2002), Leaning for the Tape",
            "hypothesis": "Quarter-end has abnormal returns from rebalancing",
            "variants": [
                {
                    "name": "Quarter End Rally",
                    "conditions": [
                        {"indicator": "month", "operator": "in", "value": [3, 6, 9, 12]},
                        {"indicator": "dayOfMonth", "operator": ">=", "value": 25},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 10.0, "max_hold_periods": 168},
                    "tags": ["TIME", "CAL_ANOMALY", "INSTITUTIONAL"],
                },
            ],
        },
        "hour_of_day": {
            "source": "Harris (1986), Intraday Trading Patterns",
            "hypothesis": "Specific intraday hours have predictable patterns",
            "variants": [
                {
                    "name": "US Market Open",
                    "conditions": [
                        {"indicator": "hourOfDay", "operator": "between", "value": [13, 16]},
                    ],
                    "exit": {"stop_loss_pct": -3.0, "take_profit_pct": 6.0, "max_hold_periods": 12},
                    "tags": ["TIME", "INTRADAY"],
                },
            ],
        },
    },
    # ------------------------------------------------------------------------
    # Technical (Wilder, Bollinger, Appel, Lane)
    # ------------------------------------------------------------------------
    "technical": {
        "rsi_oversold": {
            "source": "Wilder (1978), New Concepts in Technical Trading Systems",
            "hypothesis": "RSI < 30 indicates oversold, likely to revert upward",
            "variants": [
                {
                    "name": "RSI Oversold Classic",
                    "conditions": [
                        {"indicator": "rsi", "operator": "<", "value": 30, "params": {"period": 14}},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 10.0, "max_hold_periods": 72},
                    "tags": ["OSC", "MEAN_REVERSION"],
                },
                {
                    "name": "RSI Deep Oversold",
                    "conditions": [
                        {"indicator": "rsi", "operator": "<", "value": 20, "params": {"period": 14}},
                    ],
                    "exit": {"stop_loss_pct": -7.0, "take_profit_pct": 15.0, "max_hold_periods": 96},
                    "tags": ["OSC", "MEAN_REVERSION", "EXTREME"],
                },
                {
                    "name": "RSI Oversold + Volume",
                    "conditions": [
                        {"indicator": "rsi", "operator": "<", "value": 30, "params": {"period": 14}},
                        {"indicator": "volumeRatio", "operator": ">", "value": 1.5},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 12.0, "max_hold_periods": 72},
                    "tags": ["OSC", "VOLUME", "MEAN_REVERSION"],
                },
            ],
        },
        "rsi_overbought": {
            "source": "Wilder (1978)",
            "hypothesis": "RSI > 70 indicates overbought momentum",
            "variants": [
                {
                    "name": "RSI Overbought Momentum",
                    "conditions": [
                        {"indicator": "rsi", "operator": ">", "value": 70, "params": {"period": 14}},
                        {"indicator": "trendRegime", "operator": "==", "value": "uptrend"},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 8.0, "max_hold_periods": 48},
                    "tags": ["OSC", "MOM", "TREND"],
                },
            ],
        },
        "bollinger_mean_reversion": {
            "source": "Bollinger (1992), Using Bollinger Bands",
            "hypothesis": "Price at lower BB tends to revert to mean",
            "variants": [
                {
                    "name": "Bollinger Lower Touch",
                    "conditions": [
                        {"indicator": "bollingerPercentB", "operator": "<", "value": 0.05},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 8.0, "max_hold_periods": 48},
                    "tags": ["VOL", "MEAN_REVERSION"],
                },
                {
                    "name": "Bollinger Squeeze Breakout",
                    "conditions": [
                        {"indicator": "bollingerBandwidth", "operator": "<", "value": 0.05},
                        {"indicator": "momentum", "operator": ">", "value": 0, "params": {"period": 10}},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 15.0, "max_hold_periods": 72},
                    "tags": ["VOL", "MOM", "BREAKOUT"],
                },
            ],
        },
        "macd_crossover": {
            "source": "Appel (1979), MACD Trading Method",
            "hypothesis": "MACD bullish crossover indicates upward momentum",
            "variants": [
                {
                    "name": "MACD Bullish Cross",
                    "conditions": [
                        {"indicator": "macdCross", "operator": "==", "value": 1},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 10.0, "max_hold_periods": 96},
                    "tags": ["MACD", "CROSS", "MOM"],
                },
                {
                    "name": "MACD Histogram Rising",
                    "conditions": [
                        {"indicator": "macdHistogram", "operator": ">", "value": 0},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 8.0, "max_hold_periods": 72},
                    "tags": ["MACD", "MOM"],
                },
            ],
        },
        "golden_cross": {
            "source": "Brock, Lakonishok & LeBaron (1992), Simple Technical Trading Rules",
            "hypothesis": "SMA50 crossing above SMA200 indicates bullish trend",
            "variants": [
                {
                    "name": "Golden Cross Classic",
                    "conditions": [
                        {
                            "indicator": "maCross",
                            "operator": "==",
                            "value": 1,
                            "params": {"fastType": "sma", "fastPeriod": 50, "slowType": "sma", "slowPeriod": 200},
                        },
                    ],
                    "exit": {"stop_loss_pct": -8.0, "take_profit_pct": 20.0, "max_hold_periods": 336},
                    "tags": ["CROSS", "TREND", "LONG_TERM"],
                },
                {
                    "name": "EMA Cross Fast",
                    "conditions": [
                        {
                            "indicator": "maCross",
                            "operator": "==",
                            "value": 1,
                            "params": {"fastType": "ema", "fastPeriod": 12, "slowType": "ema", "slowPeriod": 26},
                        },
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 10.0, "max_hold_periods": 168},
                    "tags": ["CROSS", "MOM"],
                },
            ],
        },
        "adx_trend_strength": {
            "source": "Wilder (1978), ADX trend strength",
            "hypothesis": "ADX > 25 indicates strong trend worth following",
            "variants": [
                {
                    "name": "Strong Trend + Direction",
                    "conditions": [
                        {"indicator": "adx", "operator": ">", "value": 25, "params": {"period": 14}},
                        {"indicator": "plusDI", "operator": ">", "value": "minusDI"},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 12.0, "max_hold_periods": 96},
                    "tags": ["TREND", "ADX"],
                },
            ],
        },
        "stochastic_oversold": {
            "source": "Lane (1984), Lane's Stochastics",
            "hypothesis": "Stochastic < 20 indicates oversold",
            "variants": [
                {
                    "name": "Stochastic Oversold Classic",
                    "conditions": [
                        {"indicator": "stochasticK", "operator": "<", "value": 20, "params": {"period": 14}},
                        {"indicator": "stochasticD", "operator": "<", "value": 20, "params": {"period": 3}},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 8.0, "max_hold_periods": 48},
                    "tags": ["OSC", "MEAN_REVERSION"],
                },
            ],
        },
    },
    # ------------------------------------------------------------------------
    # Crypto-specific
    # ------------------------------------------------------------------------
    "crypto": {
        "btc_halving_cycle": {
            "source": "Cong, Li & Wang (2021), Tokenomics",
            "hypothesis": "BTC halving creates predictable supply shock cycles",
            "variants": [
                {
                    "name": "Post-Halving Accumulation",
                    "conditions": [
                        {"indicator": "daysSinceHalving", "operator": "between", "value": [0, 180]},
                    ],
                    "exit": {"stop_loss_pct": -10.0, "take_profit_pct": 50.0, "max_hold_periods": 720},
                    "tags": ["CRYPTO_SPECIFIC", "MACRO"],
                },
            ],
        },
        "funding_rate": {
            "source": "Hou, Liu & Wang (2021), Crypto perpetual futures",
            "hypothesis": "Extreme funding rates predict reversals",
            "variants": [
                {
                    "name": "Negative Funding Long",
                    "conditions": [
                        {"indicator": "fundingRate", "operator": "<", "value": -0.01},
                    ],
                    "exit": {"stop_loss_pct": -5.0, "take_profit_pct": 8.0, "max_hold_periods": 24},
                    "tags": ["CRYPTO_SPECIFIC", "DERIVATIVES", "CONTRARIAN"],
                },
                {
                    "name": "Positive Funding Short Squeeze",
                    "conditions": [
                        {"indicator": "fundingRate", "operator": ">", "value": 0.05},
                    ],
                    "exit": {"stop_loss_pct": -4.0, "take_profit_pct": 6.0, "max_hold_periods": 12},
                    "tags": ["CRYPTO_SPECIFIC", "DERIVATIVES"],
                },
            ],
        },
        "weekend_liquidity": {
            "source": "Aleti & Mizrach (2021), Crypto market microstructure",
            "hypothesis": "Weekend liquidity gaps create reversal opportunities",
            "variants": [
                {
                    "name": "Sunday Evening Reversal",
                    "conditions": [
                        {"indicator": "dayOfWeek", "operator": "==", "value": 6},
                        {"indicator": "hourOfDay", "operator": "between", "value": [20, 23]},
                    ],
                    "exit": {"stop_loss_pct": -3.0, "take_profit_pct": 5.0, "max_hold_periods": 12},
                    "tags": ["CRYPTO_SPECIFIC", "TIME"],
                },
            ],
        },
    },
}


# ============================================================================
# Result dataclass
# ============================================================================


@dataclass
class AcademicDiscoveryResult:
    success: bool = False
    variants_loaded: int = 0
    patterns_generated: int = 0
    patterns_inserted: int = 0
    patterns_skipped_dup: int = 0
    duration_seconds: float = 0.0
    error: str | None = None
    sample_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "success": self.success,
            "variants_loaded": self.variants_loaded,
            "patterns_generated": self.patterns_generated,
            "patterns_inserted": self.patterns_inserted,
            "patterns_skipped_dup": self.patterns_skipped_dup,
            "duration_seconds": round(self.duration_seconds, 2),
            "error": self.error,
            "sample_signals": self.sample_signals[:10],
        }


# ============================================================================
# Service
# ============================================================================


class AcademicPatternDiscoveryService:
    """Channel #3 — academic pattern catalog with deterministic exit variation."""

    DEFAULT_PATTERN_COUNT = 30  # generate this many per cycle

    async def run_discovery_cycle(
        self,
        session: AsyncSession,
        pattern_count: int = DEFAULT_PATTERN_COUNT,
    ) -> AcademicDiscoveryResult:
        start = time.time()
        result = AcademicDiscoveryResult()
        try:
            print("[AcademicDiscovery] === Starting academic discovery cycle ===")

            # 1. Flatten the catalog into a list of variant rows.
            all_variants = []
            for category, category_patterns in ACADEMIC_PATTERNS.items():
                for pattern_type, pattern_def in category_patterns.items():
                    source = pattern_def["source"]
                    hypothesis = pattern_def["hypothesis"]
                    for variant in pattern_def["variants"]:
                        all_variants.append(
                            {
                                "category": category,
                                "type": pattern_type,
                                "source": source,
                                "hypothesis": hypothesis,
                                "variant": variant,
                            }
                        )
            result.variants_loaded = len(all_variants)
            print(f"[AcademicDiscovery] Loaded {len(all_variants)} variants from catalog")

            if not all_variants:
                result.error = "Catalog is empty"
                return result

            # 2. Generate pattern instances. Cycle through variants with
            # deterministic exit variation indexed by generation count so
            # repeated runs produce repeated entry_hashes (dedup hits) for
            # variants we've already created at the same exit settings.
            patterns = self._generate_patterns(all_variants, pattern_count)
            result.patterns_generated = len(patterns)
            result.sample_signals = [p["name"] for p in patterns[:10]]
            print(f"[AcademicDiscovery] Generated {len(patterns)} pattern instances")

            # 3. Persist via the same dedup-aware insert pattern as channels #1 / #4.
            inserted, skipped = await self._persist_patterns(session, patterns)
            result.patterns_inserted = inserted
            result.patterns_skipped_dup = skipped
            result.success = True
            print(f"[AcademicDiscovery] Inserted {inserted}/{len(patterns)} patterns ({skipped} duplicates skipped)")

        except Exception as e:
            import traceback

            result.error = f"{type(e).__name__}: {e}"
            print(f"[AcademicDiscovery] FAILED: {result.error}")
            traceback.print_exc()
            try:
                await session.rollback()
            except Exception:
                pass
        finally:
            result.duration_seconds = time.time() - start
            print(f"[AcademicDiscovery] === Cycle complete in {result.duration_seconds:.1f}s ===")
        return result

    def _generate_patterns(
        self,
        all_variants: list[dict[str, Any]],
        count: int,
    ) -> list[dict[str, Any]]:
        """
        Generate `count` pattern instances by cycling through variants.

        Each variant gets up to N exit-parameter modulations, indexed by the
        generation number. Modulations are deterministic (no `random`) so
        the entry_hash dedup catches genuine duplicates instead of
        accumulating noise on every run.
        """
        # 5 deterministic exit variations: (stop_modulation, tp_modulation,
        # hold_modulation). Cycled through to give the same variant up to
        # 5 distinct exit profiles.
        EXIT_MODULATIONS = [
            (0.0, 0.0, 0),  # canonical
            (-1.0, 2.0, 24),  # tighter stop, wider TP, longer hold
            (1.0, -2.0, -12),  # looser stop, tighter TP, shorter hold
            (-0.5, 4.0, 48),  # slightly tighter, wider TP, much longer hold
            (0.5, -1.0, -6),  # slightly looser, tighter TP, slightly shorter hold
        ]

        patterns = []
        for i in range(count):
            v = all_variants[i % len(all_variants)]
            variant = v["variant"]
            exit_base = variant["exit"]
            stop_mod, tp_mod, hold_mod = EXIT_MODULATIONS[(i // len(all_variants)) % len(EXIT_MODULATIONS)]

            exit_conditions = {
                "stop_loss_pct": round(exit_base["stop_loss_pct"] + stop_mod, 1),
                "take_profit_pct": round(exit_base["take_profit_pct"] + tp_mod, 1),
                "max_hold_periods": max(12, exit_base["max_hold_periods"] + hold_mod),
            }

            patterns.append(
                {
                    "pattern_id": f"academic_{uuid.uuid4().hex[:12]}",
                    "name": f"{variant['name']}",
                    "origin": "academic",
                    "entry_conditions": variant["conditions"],
                    "exit_conditions": exit_conditions,
                    "_meta": {
                        "category": v["category"],
                        "type": v["type"],
                        "source": v["source"],
                        "hypothesis": v["hypothesis"],
                        "tags": variant.get("tags", []),
                    },
                }
            )
        return patterns

    async def _persist_patterns(
        self,
        session: AsyncSession,
        patterns: list[dict[str, Any]],
    ) -> tuple[int, int]:
        """
        Insert one at a time with the canonical entry_hash dedup. Same shape
        as channel #1 / #4 _persist_patterns.
        """
        from Fast_Swarm.utilities.pattern_hash import canonical_pattern_hash

        inserted = 0
        skipped_dup = 0
        for p in patterns:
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
                            CAST(:entry AS jsonb), CAST(:exit AS jsonb),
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
            except Exception as e:
                print(f"[AcademicDiscovery] Insert failed for {p['name']}: {e}")
                try:
                    await session.rollback()
                except Exception:
                    pass
        return inserted, skipped_dup
