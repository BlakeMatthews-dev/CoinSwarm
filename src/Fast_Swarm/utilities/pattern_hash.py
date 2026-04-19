"""
Canonical content hash for patterns.

Used by both discovery channels (#1 LLM chaos and #4 ML statistical) to
compute a deterministic SHA256 of the (entry_conditions, exit_conditions,
symbol, timeframe) tuple. Matches the digest() expression used in
migrations/009_pattern_entry_hash.sql so the application-level hash and
the DB-side backfill hash are guaranteed identical.

Why this lives in its own module: both channels need it, the matcher
service eventually will too, and avoiding circular imports between
utilities/pattern_discovery.py and utilities/ml_pattern_discovery.py.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_pattern_hash(
    entry_conditions: Any,
    exit_conditions: Any,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> str:
    """
    Compute the canonical SHA256 hash of a pattern's defining content.

    The hash MUST match the SQL expression in migration 009:

        encode(
            digest(
                coalesce(entry_conditions::text, '[]')
                || '|' || coalesce(exit_conditions::text, '[]')
                || '|' || coalesce(symbol, '')
                || '|' || coalesce(timeframe, ''),
                'sha256'
            ),
            'hex'
        )

    PostgreSQL's jsonb canonicalization sorts keys at storage time, so
    `jsonb::text` is stable. To match that we serialize via json.dumps
    with `sort_keys=True` and `separators=(',', ':')`.

    Args:
        entry_conditions: list/dict of entry conditions, OR a JSON string,
                          OR None (treated as empty list "[]")
        exit_conditions: same shape
        symbol: trade symbol or None
        timeframe: e.g. "1h", "5m", or None

    Returns:
        Lowercase hex SHA256 (64 chars)
    """
    entry_text = _canonical_jsonb_text(entry_conditions)
    exit_text = _canonical_jsonb_text(exit_conditions)
    sym = symbol or ""
    tf = timeframe or ""
    payload = f"{entry_text}|{exit_text}|{sym}|{tf}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _canonical_jsonb_text(value: Any) -> str:
    """
    Render a value to the SAME text form Postgres uses for jsonb::text.

    Postgres jsonb::text rules:
      - Object keys are sorted alphabetically
      - Whitespace is removed (no spaces between tokens)
      - Numeric values are normalized
      - Strings keep their original quoting

    Python json.dumps with sort_keys=True + separators=(',', ':') matches
    this for the shapes pattern data uses (lists of dicts with string
    keys and primitive values). Floats are a known edge case (jsonb may
    normalize 1.0 to 1, but discovery code never produces fractional
    values that would hit this) — accept the risk for now.

    None becomes "[]" to match the SQL `coalesce(..., '[]')`.
    Already-serialized strings are passed through (assumed canonical).
    """
    if value is None:
        return "[]"
    if isinstance(value, str):
        # Caller already serialized — trust them. This branch supports
        # the channel #1 path which JSON-dumps before INSERT.
        return value
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError):
        # Fallback for non-JSON-serializable input — at least produces a
        # stable string. Should never happen in practice but defensive.
        return repr(value)
