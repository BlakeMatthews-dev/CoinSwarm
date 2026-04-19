"""
Temporal guard to prevent lookahead bias.

CRITICAL: This ensures pattern discovery, backtests, and any model inference
never see future data. Lookahead bias is the most common silent cause of
overfitting in trading systems — a feature that "predicts" the future
because it was *computed* with the future already known.

Ported from legacy/coinswarm-1/local-utilities/ml/temporal/temporal_guard.py
2026-04-08. Dropped the legacy `logging_config` dependency in favor of the
stdlib `logging` module. `LookaheadBiasError` is defined inline since the
legacy `core.exceptions` module isn't on the live tree.

Usage patterns:

    # Per-call validation in a backtest loop
    guard = TemporalGuard(current_time=bar_time)
    guard.validate_input({"timestamp": indicator_ts, ...})

    # Context manager (preferred for backtests that step through bars)
    with BacktestTemporalContext(guard, bar_time):
        result = my_function(...)

    # Strict mode (default): raises on violation
    # Non-strict: logs warning, records, continues
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class LookaheadBiasError(ValueError):
    """
    Raised when input data references a timestamp newer than the
    current backtest time. This is a CRITICAL data-correctness error —
    it means a feature is using information that wouldn't have been
    available in real time.
    """

    def __init__(self, message: str, *, data_time: int | None = None, current_time: int | None = None):
        super().__init__(message)
        self.data_time = data_time
        self.current_time = current_time


class TemporalGuard:
    """
    Enforces strict temporal ordering to prevent lookahead bias.

    Strict mode (default): raises LookaheadBiasError on any future-data
    leak. Non-strict: logs and records the violation but continues — useful
    when retrofitting a system that may have latent leaks you want to
    surface gradually.

    The guard validates one of:
    - A `timestamp` field in the input dict
    - Each `timestamp` in a `candles` list
    - Each entry in a `prices_timestamps` list

    Future scope (not in this initial port):
    - Validate DataFrames directly via a `validate_dataframe(df, time_col)` method
    - Hook into pandas via a Series subclass that auto-validates on access
    """

    def __init__(
        self,
        current_time: datetime | None = None,
        strict: bool = True,
        tolerance_ms: int = 0,
    ):
        self.current_time = current_time
        self.strict = strict
        self.tolerance_ms = tolerance_ms
        self._violations: list[dict[str, Any]] = []
        self._checks_performed = 0

    def set_current_time(self, time: datetime) -> None:
        """Update the current time (for backtest progression)."""
        self.current_time = time

    def set_current_timestamp(self, timestamp_ms: int) -> None:
        """Update the current time from a Unix timestamp in milliseconds."""
        self.current_time = datetime.utcfromtimestamp(timestamp_ms / 1000)

    def validate_input(self, input_data: dict[str, Any]) -> bool:
        """
        Validate that input data does not contain future information.

        Returns True if valid. In strict mode, raises LookaheadBiasError on
        violation; in non-strict mode, returns False after logging.
        """
        if self.current_time is None:
            return True  # No constraint set

        self._checks_performed += 1
        current_ts = int(self.current_time.timestamp() * 1000)

        # Top-level timestamp field
        data_ts = input_data.get("timestamp")
        if data_ts is not None:
            if isinstance(data_ts, datetime):
                data_ts = int(data_ts.timestamp() * 1000)
            if data_ts > current_ts + self.tolerance_ms:
                return self._handle_violation(
                    {
                        "type": "future_timestamp",
                        "field": "timestamp",
                        "data_time": data_ts,
                        "current_time": current_ts,
                        "delta_ms": data_ts - current_ts,
                    }
                )

        # Candles array
        for i, candle in enumerate(input_data.get("candles", []) or []):
            candle_ts = candle.get("timestamp", 0) if isinstance(candle, dict) else 0
            if isinstance(candle_ts, datetime):
                candle_ts = int(candle_ts.timestamp() * 1000)
            if candle_ts > current_ts + self.tolerance_ms:
                return self._handle_violation(
                    {
                        "type": "future_candle",
                        "candle_index": i,
                        "data_time": candle_ts,
                        "current_time": current_ts,
                        "delta_ms": candle_ts - current_ts,
                    }
                )

        # Prices array (parallel timestamps)
        for i, ts in enumerate(input_data.get("prices_timestamps", []) or []):
            if isinstance(ts, datetime):
                ts = int(ts.timestamp() * 1000)
            if ts > current_ts + self.tolerance_ms:
                return self._handle_violation(
                    {
                        "type": "future_price",
                        "price_index": i,
                        "data_time": ts,
                        "current_time": current_ts,
                        "delta_ms": ts - current_ts,
                    }
                )

        return True

    def validate_indicator_lookup(
        self,
        symbol: str,
        timeframe: str,
        indicator_timestamp_ms: int,
        trade_entry_timestamp_ms: int,
    ) -> bool:
        """
        Specialized check for the channel #1 / #4 indicator lookup pattern.

        When discovery hydrates a chaos trade with the indicator values
        from `enhanced_candles` at the trade's entry time, those indicator
        values must be from the SAME bar or an EARLIER bar — never from
        a bar that closed after the trade entered.

        Returns True if valid. Raises in strict mode on violation.
        """
        self._checks_performed += 1
        if indicator_timestamp_ms > trade_entry_timestamp_ms + self.tolerance_ms:
            return self._handle_violation(
                {
                    "type": "future_indicator_for_trade",
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "data_time": indicator_timestamp_ms,
                    "current_time": trade_entry_timestamp_ms,
                    "delta_ms": indicator_timestamp_ms - trade_entry_timestamp_ms,
                }
            )
        return True

    def _handle_violation(self, violation: dict[str, Any]) -> bool:
        self._violations.append(violation)
        msg = (
            f"Lookahead bias detected: {violation['type']} — "
            f"data time {violation.get('data_time')} is "
            f"{violation['delta_ms']}ms after current time {violation['current_time']}"
        )
        if self.strict:
            raise LookaheadBiasError(
                msg,
                data_time=violation.get("data_time", 0),
                current_time=violation["current_time"],
            )
        logger.warning("[TemporalGuard] %s", msg)
        return False

    def get_violations(self) -> list[dict[str, Any]]:
        return list(self._violations)

    def clear_violations(self) -> None:
        self._violations.clear()

    def get_stats(self) -> dict[str, Any]:
        return {
            "checks_performed": self._checks_performed,
            "violations_count": len(self._violations),
            "strict_mode": self.strict,
            "current_time": self.current_time.isoformat() if self.current_time else None,
            "tolerance_ms": self.tolerance_ms,
        }

    def reset(self) -> None:
        self._violations.clear()
        self._checks_performed = 0
        self.current_time = None


class BacktestTemporalContext:
    """
    Context manager that sets the guard's current_time on enter and
    restores the previous value on exit. Use this when stepping through
    bars in a backtest:

        guard = TemporalGuard(strict=True)
        for bar in candles:
            with BacktestTemporalContext(guard, bar.time):
                features = compute_features(...)  # raises if any feature
                                                   # references a future bar
    """

    def __init__(self, guard: TemporalGuard, candle_time: datetime):
        self.guard = guard
        self.candle_time = candle_time
        self.previous_time: datetime | None = None

    def __enter__(self) -> "BacktestTemporalContext":
        self.previous_time = self.guard.current_time
        self.guard.set_current_time(self.candle_time)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.guard.set_current_time(self.previous_time) if self.previous_time else None
        return False
