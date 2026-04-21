"""
Prose-to-pattern extractor for Channel #2.

Takes a `ScrapedArticle` (a TA blog post / indicator definition / lesson)
and converts it into a single validated pattern dict that the persist
layer can INSERT into the patterns table.

Strategy: LLM-first via the shared `llm_client.call_llm()`, with a
narrow regex fallback for the simple "X crosses above/below Y" or
"X > value" templates that don't need an LLM. The output is validated
against `INDICATOR_ALIASES.values()` — any pattern referencing an
indicator the engine doesn't compute is dropped, not stored.

Strict invariant: ONE pattern per article. Don't ask the LLM to enumerate
five variations. Determinism + dedup convergence is more valuable than
volume here.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from Fast_Swarm.local_agents.backtest.pattern_matcher import INDICATOR_ALIASES
from Fast_Swarm.utilities.llm_client import call_llm
from Fast_Swarm.utilities.scrapers.base import ScrapedArticle

# All canonical indicator names the engine knows how to evaluate.
VALID_INDICATORS: frozenset[str] = frozenset(INDICATOR_ALIASES.values())

# Defaults applied when the prose doesn't specify exit conditions.
DEFAULT_STOP_LOSS_PCT = -3.0
DEFAULT_TAKE_PROFIT_PCT = 6.0
DEFAULT_MAX_HOLD = 48

# Don't even try articles shorter than this — likely a stub or nav page.
MIN_PROSE_CHARS = 500

VALID_OPERATORS: frozenset[str] = frozenset(
    {
        ">",
        "<",
        ">=",
        "<=",
        "==",
        "crosses_above",
        "crosses_below",
        "between",
        "not_between",
    }
)

# Operators whose `value` field MUST be a 2-element list/tuple [low, high].
RANGE_OPERATORS: frozenset[str] = frozenset({"between", "not_between"})

# Variation expansion knobs.
# THRESHOLD_SWEEP_RADIUS: how many integer steps to sweep around the
# extracted threshold (so 5 = base ± 1..5 → 10 extras + base = 11 patterns).
# BAND_HALF_WIDTH: half-width for the auto-generated between/not_between
# variants.
THRESHOLD_SWEEP_RADIUS = 5
BAND_HALF_WIDTH = 5


def _build_prompt(article: ScrapedArticle) -> str:
    indicator_list = ", ".join(sorted(VALID_INDICATORS))
    body = article.prose[:6000]
    return f"""You convert technical-analysis articles into ONE structured pattern JSON \
for a backtesting engine. Output VALID JSON and nothing else.

ALLOWED INDICATOR NAMES (use EXACTLY these, case-sensitive):
{indicator_list}

OUTPUT SCHEMA (one pattern):
{{
  "name": "<short pattern name>",
  "entry_conditions": [
    {{"indicator": "<name>", "operator": "<one of: > < >= <= == crosses_above crosses_below>",
      "value": <number>}}
  ],
  "exit_conditions": {{
    "stop_loss_pct": <negative float>,
    "take_profit_pct": <positive float>,
    "max_hold_periods": <int>
  }}
}}

EXTRACTION RULES — read carefully:
- Be AGGRESSIVE about extraction. If the article describes an indicator (RSI, MACD, ADX, \
Stochastic, Williams %R, CCI, MFI, etc.), you MUST extract the canonical entry rule for \
that indicator EVEN IF you have to infer it from the indicator's well-known standard usage.
- Examples of canonical rules you should infer:
  * RSI article → "rsi_14 < 30" (oversold) or "rsi_14 > 70" (overbought)
  * MACD article → "macd_histogram crosses_above 0" (bullish crossover)
  * Stochastic article → "stoch_k < 20" (oversold)
  * Williams %R article → "willr_14 < -80" (oversold)
  * ADX article → "adx_14 > 25" (trending)
  * CCI article → "cci_14 < -100" (oversold)
- Only output {{"skip": true}} if the article is COMPLETELY off-topic (e.g. a news \
piece, a glossary index page, an account-management tutorial). A page that just \
explains an indicator IS a valid entry-rule source — extract the standard rule.
- 1 to 4 entry conditions. Prefer fewer (1 condition is fine).
- Defaults when the prose doesn't specify exits: stop_loss_pct={DEFAULT_STOP_LOSS_PCT}, \
take_profit_pct={DEFAULT_TAKE_PROFIT_PCT}, max_hold_periods={DEFAULT_MAX_HOLD}.
- Use ONLY indicator names from the allowed list above. If you want to reference an \
indicator the list doesn't have, drop the entire pattern (output skip).
- Output JSON only. No prose, no markdown fences, no commentary, no thinking aloud.

EXAMPLE INPUT:
"The Relative Strength Index (RSI) is a momentum oscillator developed by J. Welles \
Wilder. It oscillates between 0 and 100. Traditionally, RSI readings above 70 indicate \
overbought conditions, while readings below 30 indicate oversold conditions."

EXAMPLE OUTPUT:
{{"name":"RSI Oversold","entry_conditions":[{{"indicator":"rsi_14","operator":"<","value":30}}],\
"exit_conditions":{{"stop_loss_pct":-3.0,"take_profit_pct":6.0,"max_hold_periods":48}}}}

NOW CONVERT THIS ARTICLE:
TITLE: {article.title}
SOURCE: {article.source}
BODY: {body}
"""


def _strip_json_fences(s: str) -> str:
    """LLMs sometimes wrap JSON in ```json fences despite instructions."""
    s = s.strip()
    if s.startswith("```"):
        # Drop the first line (```json or ```) and the trailing ```.
        lines = s.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def _extract_json_object(s: str) -> dict[str, Any] | None:
    """Find the first balanced JSON object in s and parse it."""
    s = _strip_json_fences(s)
    start = s.find("{")
    if start < 0:
        return None
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(s)):
        ch = s[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = s[start : i + 1]
                    try:
                        return json.loads(blob)
                    except Exception:
                        return None
    return None


def _validate_and_normalize(raw: dict[str, Any]) -> dict[str, Any] | None:
    """
    Confirm the LLM output meets the schema and only references valid
    indicators. Returns the normalized pattern dict, or None on rejection.
    """
    if raw.get("skip") is True:
        return None
    name = raw.get("name")
    entry = raw.get("entry_conditions")
    exit_c = raw.get("exit_conditions") or {}

    if not isinstance(name, str) or not name.strip():
        return None
    if not isinstance(entry, list) or not 1 <= len(entry) <= 4:
        return None

    normalized_entry: list[dict[str, Any]] = []
    for cond in entry:
        if not isinstance(cond, dict):
            return None
        ind = cond.get("indicator")
        op = cond.get("operator")
        val = cond.get("value")
        if ind not in VALID_INDICATORS:
            return None
        if op not in VALID_OPERATORS:
            return None
        if op in RANGE_OPERATORS:
            # between / not_between: value is a 2-element [low, high] list
            if not isinstance(val, (list, tuple)) or len(val) != 2:
                return None
            try:
                lo = float(val[0])
                hi = float(val[1])
            except (TypeError, ValueError):
                return None
            if lo == hi:
                return None
            normalized_entry.append(
                {
                    "indicator": ind,
                    "operator": op,
                    "value": [min(lo, hi), max(lo, hi)],
                }
            )
        else:
            # numeric or indicator-reference value
            if isinstance(val, str):
                if val not in VALID_INDICATORS:
                    return None
            elif not isinstance(val, (int, float)):
                return None
            normalized_entry.append({"indicator": ind, "operator": op, "value": val})

    sl = exit_c.get("stop_loss_pct", DEFAULT_STOP_LOSS_PCT)
    tp = exit_c.get("take_profit_pct", DEFAULT_TAKE_PROFIT_PCT)
    hold = exit_c.get("max_hold_periods", DEFAULT_MAX_HOLD)
    try:
        sl = float(sl)
        tp = float(tp)
        hold = int(hold)
    except (TypeError, ValueError):
        sl, tp, hold = DEFAULT_STOP_LOSS_PCT, DEFAULT_TAKE_PROFIT_PCT, DEFAULT_MAX_HOLD
    # Sanity bounds.
    if not (-50.0 <= sl < 0):
        sl = DEFAULT_STOP_LOSS_PCT
    if not (0 < tp <= 100.0):
        tp = DEFAULT_TAKE_PROFIT_PCT
    if not (4 <= hold <= 720):
        hold = DEFAULT_MAX_HOLD

    return {
        "name": name.strip()[:120],
        "entry_conditions": normalized_entry,
        "exit_conditions": {
            "stop_loss_pct": round(sl, 2),
            "take_profit_pct": round(tp, 2),
            "max_hold_periods": hold,
        },
    }


# --------------------------------------------------------------------------
# Regex fallback (used when the LLM is unreachable)
# --------------------------------------------------------------------------

# Match phrases like "RSI > 70", "rsi above 30", "MACD crosses above signal".
_REGEX_NUMERIC_RULE = re.compile(
    r"\b(rsi|macd|adx|cci|mfi|stoch_?k|stoch_?d|atr|obv|smi|willr|cmo|tsi|trix|roc|mom|ao|uo|natr)"
    r"\s*(?:is\s*)?(?:above|over|greater than|>=?|cross(?:es|ed)?\s*above)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_REGEX_BELOW_RULE = re.compile(
    r"\b(rsi|macd|adx|cci|mfi|stoch_?k|stoch_?d|atr|obv|smi|willr|cmo|tsi|trix|roc|mom|ao|uo|natr)"
    r"\s*(?:is\s*)?(?:below|under|less than|<=?|cross(?:es|ed)?\s*below)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _regex_extract(article: ScrapedArticle) -> dict[str, Any] | None:
    """Tiny fallback covering the most common 'X above N' / 'X below N' templates."""
    prose = article.prose
    conds: list[dict[str, Any]] = []

    for m in _REGEX_NUMERIC_RULE.finditer(prose):
        ind_alias = m.group(1).lower().replace(" ", "")
        canonical = INDICATOR_ALIASES.get(ind_alias)
        if not canonical or canonical not in VALID_INDICATORS:
            continue
        conds.append(
            {
                "indicator": canonical,
                "operator": "crosses_above",
                "value": float(m.group(2)),
            }
        )
        if len(conds) >= 4:
            break

    if len(conds) < 4:
        for m in _REGEX_BELOW_RULE.finditer(prose):
            ind_alias = m.group(1).lower().replace(" ", "")
            canonical = INDICATOR_ALIASES.get(ind_alias)
            if not canonical or canonical not in VALID_INDICATORS:
                continue
            conds.append(
                {
                    "indicator": canonical,
                    "operator": "crosses_below",
                    "value": float(m.group(2)),
                }
            )
            if len(conds) >= 4:
                break

    if not conds:
        return None

    raw = {
        "name": (article.title[:80] + " (regex)") if article.title else "Web TA Pattern",
        "entry_conditions": conds[:4],
        "exit_conditions": {
            "stop_loss_pct": DEFAULT_STOP_LOSS_PCT,
            "take_profit_pct": DEFAULT_TAKE_PROFIT_PCT,
            "max_hold_periods": DEFAULT_MAX_HOLD,
        },
    }
    return _validate_and_normalize(raw)


# --------------------------------------------------------------------------
# Variation expansion
# --------------------------------------------------------------------------


# Operators we know how to sweep — purely numeric, single-value comparisons.
# crosses_above/crosses_below are included because for variation purposes
# they're identical to >=/<= — the threshold sweep is the interesting axis.
_SWEEPABLE_OPS: frozenset[str] = frozenset(
    {
        "<",
        "<=",
        ">",
        ">=",
        "==",
        "crosses_above",
        "crosses_below",
    }
)


def _expand_one_condition(
    base_cond: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Generate the threshold sweep + range variants for ONE numeric entry
    condition. Returns a list that always INCLUDES the base condition.

    For a sweepable numeric condition (e.g. `rsi_14 < 30`):
      - 11 sweep variants: < 25, < 26, ..., < 30, ..., < 35
      - 1 between variant: between [25, 35]
      - 1 not_between variant: not_between [25, 35]
      → 13 conditions total

    For non-sweepable conditions (cross_above/cross_below, indicator-vs-
    indicator references, between/not_between already), returns just the
    base — those are not expanded by v1.
    """
    op = base_cond.get("operator")
    val = base_cond.get("value")
    indicator = base_cond.get("indicator")

    if op not in _SWEEPABLE_OPS or not isinstance(val, (int, float)) or indicator not in VALID_INDICATORS:
        return [base_cond]

    base_val = float(val)
    out: list[dict[str, Any]] = []

    # Threshold sweep: integer steps in ±THRESHOLD_SWEEP_RADIUS around base.
    for step in range(-THRESHOLD_SWEEP_RADIUS, THRESHOLD_SWEEP_RADIUS + 1):
        new_val = base_val + step
        # Round to int when the base was integer-aligned (most TA thresholds
        # are like 30, 70, etc.); preserve decimals otherwise.
        if base_val == int(base_val):
            new_val_out: int | float = int(new_val)
        else:
            new_val_out = round(new_val, 2)
        out.append({"indicator": indicator, "operator": op, "value": new_val_out})

    # Range variants: between and not_between using [base - half, base + half]
    lo = base_val - BAND_HALF_WIDTH
    hi = base_val + BAND_HALF_WIDTH
    if base_val == int(base_val):
        lo_out: int | float = int(lo)
        hi_out: int | float = int(hi)
    else:
        lo_out = round(lo, 2)
        hi_out = round(hi, 2)
    out.append(
        {
            "indicator": indicator,
            "operator": "between",
            "value": [lo_out, hi_out],
        }
    )
    out.append(
        {
            "indicator": indicator,
            "operator": "not_between",
            "value": [lo_out, hi_out],
        }
    )
    return out


def _condition_label(cond: dict[str, Any]) -> str:
    """Human-readable suffix for a condition's name."""
    ind = cond.get("indicator", "?")
    op = cond.get("operator", "?")
    val = cond.get("value")
    if isinstance(val, list):
        return f"{ind} {op} [{val[0]},{val[1]}]"
    return f"{ind} {op} {val}"


def expand_variations(base_pattern: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Take one validated base pattern and produce the full variation set.

    Strategy: explode each numeric condition INDEPENDENTLY, holding the
    other conditions fixed. For a 1-condition base, that's ~13 patterns.
    For a 2-condition base, it's ~26 (13 expansions of cond #0 + 13 of
    cond #1) — NOT 13×13=169. Independent expansion keeps the volume
    sane while still hitting every threshold the user cares about.

    The base pattern itself is always included as-is so the original
    extracted pattern survives the expansion.
    """
    base_entry = base_pattern.get("entry_conditions") or []
    if not base_entry:
        return [base_pattern]

    out: list[dict[str, Any]] = [base_pattern]
    seen_keys: set[str] = set()

    def _key_for(entry_list: list[dict[str, Any]]) -> str:
        # Order-insensitive key for in-memory dedup before hash dedup hits.
        parts = sorted(_condition_label(c) for c in entry_list)
        return "|".join(parts)

    seen_keys.add(_key_for(base_entry))

    for idx, cond in enumerate(base_entry):
        variants = _expand_one_condition(cond)
        if len(variants) <= 1:
            continue
        for v in variants:
            new_entry = list(base_entry)
            new_entry[idx] = v
            key = _key_for(new_entry)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            new_pattern = {
                **base_pattern,
                # Each variant gets a fresh pattern_id so they DB-INSERT
                # as distinct rows. The entry_hash dedup catches any
                # cross-source duplicates.
                "pattern_id": f"web_{uuid.uuid4().hex[:12]}",
                "name": f"{base_pattern.get('name', 'web')} | {_condition_label(v)}",
                "entry_conditions": new_entry,
                "_meta": {
                    **(base_pattern.get("_meta") or {}),
                    "variant_of": base_pattern.get("name"),
                    "variant_condition_idx": idx,
                },
            }
            out.append(new_pattern)
    return out


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------


async def prose_to_pattern(article: ScrapedArticle) -> dict[str, Any] | None:
    """
    Convert a single ScrapedArticle into a single pattern dict ready for
    `_persist_patterns`. Returns None if extraction failed or the article
    isn't usable.

    The returned dict has the standard channel-#1/#3/#4 shape:
        {
          "pattern_id": "web_<12hex>",
          "name": "...",
          "origin": "web_scrape",
          "entry_conditions": [...],
          "exit_conditions": {...},
          "_meta": {"source": "...", "url": "...", "title": "..."},
        }
    """
    if not article.prose or len(article.prose) < MIN_PROSE_CHARS:
        return None

    pattern: dict[str, Any] | None = None

    # 1. LLM-first.
    try:
        prompt = _build_prompt(article)
        raw_text = await call_llm(prompt)
    except Exception as e:
        print(f"[extractor] LLM call failed for {article.url}: {e}")
        raw_text = None

    if raw_text:
        parsed = _extract_json_object(raw_text)
        if parsed is not None:
            pattern = _validate_and_normalize(parsed)

    # 2. Regex fallback.
    if pattern is None:
        pattern = _regex_extract(article)

    if pattern is None:
        return None

    return {
        "pattern_id": f"web_{uuid.uuid4().hex[:12]}",
        "name": pattern["name"],
        "origin": "web_scrape",
        "entry_conditions": pattern["entry_conditions"],
        "exit_conditions": pattern["exit_conditions"],
        "_meta": {
            "source": article.source,
            "url": article.url,
            "title": article.title,
            "indicators_mentioned": article.indicators_mentioned,
        },
    }
