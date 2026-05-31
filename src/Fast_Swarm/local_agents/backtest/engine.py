"""
Local Backtest Engine for Agent Evolution.

Runs backtests against real OHLCV data and returns TradeRecords
compatible with the evolution system.

Execution Model (realistic):
- Signal generated on bar N using close price and indicators
- Entry executed at bar N+1's OPEN price (not bar N's close)
- Stop-loss/take-profit checked intra-bar using HIGH/LOW
- Condition-based exits deferred to next bar's open
- Same-candle re-entry prevented after exit

Exit Strategies:
- FIXED: Standard stop-loss/take-profit
- TRAILING_*: Trailing stop at fixed percentage from peak
- DYNAMIC_TRAIL: Logarithmic trail widening (tight at 0% profit -> wide at 100%)
- SCALED_OUT: Partial exits at profit milestones
- BREAKEVEN_TRAIL: Move stop to entry after +X% profit
- ATR_TRAIL: 2x ATR trailing stop
- ACCUMULATION: Capped max drawdown for high-conviction assets (BTC, ETH, SOL)
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from Fast_Swarm.Backtest.Services.backtest_service import (  # noqa: F401
    TIER1_ASSETS,
    TIER2_ASSETS,
    TIER3_ASSETS,
    TRADING_COSTS,
    get_asset_tier,
    get_trading_costs_pct,
)
from Fast_Swarm.Constants.trading_rules import PATTERN_MATCH_THRESHOLD
from Fast_Swarm.local_agents.backtest.data import OHLCVLoader
from Fast_Swarm.local_agents.backtest.pattern_matcher import evaluate_conditions
from Fast_Swarm.local_agents.core.decision import DecisionZone, determine_zone
from Fast_Swarm.local_agents.core.state import AgentRecord, TradeRecord
from Fast_Swarm.local_agents.core.traits import AgentTraits
from Fast_Swarm.local_agents.shared.fast_inference import DecisionRequest, FastDecisionEngine


@dataclass
class PrecomputedWindow:
    """Pre-extracted numpy arrays for one (asset, timeframe, window) triple.

    Created once per window, shared across all pattern tests. Eliminates
    redundant DataFrame slicing and numpy extraction when testing 465+
    patterns on the same candle data.
    """

    asset: str
    timeframe: str
    start_ts: int
    end_ts: int
    close_arr: object  # np.ndarray
    open_arr: object
    high_arr: object
    low_arr: object
    timestamp_arr: object
    indicator_arrays: dict[str, object]
    indicator_cols: list[str]
    n_candles: int
    trade_start_idx: int
    costs_pct: float

    @staticmethod
    def from_candles(
        candles_df,
        asset: str,
        timeframe: str,
        start_ts: int | None,
        end_ts: int | None,
        config: BacktestConfig | None = None,
    ) -> PrecomputedWindow | None:
        if config is None:
            config = BacktestConfig()
        if len(candles_df) < config.min_candles_warmup:
            return None
        base_cols = {"timestamp", "open", "high", "low", "close", "volume", "asset", "timeframe"}
        skip_cols = {"regime", "computed_at", "index", "time", "symbol", "timeframe", "exchange", "enriched_at"}
        indicator_cols = [
            c
            for c in candles_df.columns
            if c not in base_cols
            and c not in skip_cols
            and candles_df[c].dtype in ["float64", "int64", "float32", "int32"]
        ]
        indicator_arrays = {col: candles_df[col].to_numpy() for col in indicator_cols}
        close_arr = candles_df["close"].to_numpy()
        open_arr = candles_df["open"].to_numpy()
        high_arr = candles_df["high"].to_numpy()
        low_arr = candles_df["low"].to_numpy()
        timestamp_arr = candles_df["timestamp"].to_numpy()
        n_candles = len(candles_df)
        trade_start_idx = config.min_candles_warmup
        if start_ts is not None:
            for idx in range(len(timestamp_arr)):
                if int(timestamp_arr[idx]) >= start_ts:
                    trade_start_idx = max(trade_start_idx, idx)
                    break
        costs_pct = get_trading_costs_pct(asset) if config.include_costs else 0.0
        return PrecomputedWindow(
            asset=asset,
            timeframe=timeframe,
            start_ts=start_ts or 0,
            end_ts=end_ts or 0,
            close_arr=close_arr,
            open_arr=open_arr,
            high_arr=high_arr,
            low_arr=low_arr,
            timestamp_arr=timestamp_arr,
            indicator_arrays=indicator_arrays,
            indicator_cols=indicator_cols,
            n_candles=n_candles,
            trade_start_idx=trade_start_idx,
            costs_pct=costs_pct,
        )
from Fast_Swarm.local_agents.shared.llm_client import AIZoneHandler, AIZoneMode

# =============================================================================
# Exit Strategy Types
# =============================================================================


class ExitStrategy(Enum):
    """Available exit strategies for backtesting."""

    FIXED = "fixed"  # Fixed TP/SL only
    TRAILING_2PCT = "trailing_2pct"  # 2% trailing stop
    TRAILING_3PCT = "trailing_3pct"  # 3% trailing stop
    TRAILING_5PCT = "trailing_5pct"  # 5% trailing stop
    DYNAMIC_TRAIL = "dynamic_trail"  # Logarithmic widening (2% → 12%)
    SCALED_OUT = "scaled_out"  # 25% exit at each milestone
    BREAKEVEN_TRAIL = "breakeven_trail"  # Move to breakeven after +5%
    ATR_TRAIL = "atr_trail"  # 2x ATR from highwater
    ACCUMULATION = "accumulation"  # Capped max drawdown for majors (default 50%)


# =============================================================================
# Accumulation Mode
#
# BTC: Hold through ANY drawdown. Never forced exit. Patient capital.
# ETH/SOL: Accumulation treatment but capped at ACCUMULATION_MAX_DRAWDOWN_PCT.
#   Sold only to BTC (cross pairs), never to USD.
# ALTS: Everything else - short-term profit attempts WITH stop losses.
# =============================================================================

# BTC only - truly unlimited hold, no forced exit ever
BTC_ONLY_ASSETS = {
    "BTC",
    "BTC-USD",
    "BTCUSDT",
    "BTCUSD",
}

# ETH/SOL USD pairs - accumulation but capped drawdown
ETH_SOL_USD_ASSETS = {
    "ETH",
    "SOL",
    "ETH-USD",
    "SOL-USD",
    "ETHUSDT",
    "SOLUSDT",
    "ETHUSD",
    "SOLUSD",
}

MAJOR_USD_ASSETS = BTC_ONLY_ASSETS | ETH_SOL_USD_ASSETS

# CROSS PAIRS: Trade ratios to accumulate more of base asset
# ETH/SOL sold to BTC, not to USD
CROSS_PAIR_ASSETS = {
    "ETH/BTC",
    "ETHBTC",
    "ETH-BTC",
    "SOL/BTC",
    "SOLBTC",
    "SOL-BTC",
    "SOL/ETH",
    "SOLETH",
    "SOL-ETH",
    "BTC/ETH",
    "BTCETH",
    "BTC-ETH",
    "BTC/SOL",
    "BTCSOL",
    "BTC-SOL",
    "ETH/SOL",
    "ETHSOL",
    "ETH-SOL",
}

ACCUMULATION_ASSETS = MAJOR_USD_ASSETS | CROSS_PAIR_ASSETS


# =============================================================================
# Dynamic Trail Calculation
# =============================================================================


def calculate_dynamic_trail(
    profit_pct: float,
    base_trail: float = 2.0,
    max_trail: float = 12.0,
    log_scale: float = 2.5,
) -> float:
    """
    Calculate trail percentage based on current profit.

    Uses logarithmic scaling so trail widens as profit grows,
    but with diminishing increases (protects gains better).

    Philosophy: Small gains = tight protection, big gains = room to run.
      - 0% profit  -> 2.0% trail (tight)
      - 10% profit -> 4.0% trail
      - 50% profit -> 7.0% trail
      - 100% profit -> 9.0% trail (moonshot mode)

    Args:
        profit_pct: Current profit percentage (e.g., 10.0 for 10%)
        base_trail: Minimum trail at 0% profit
        max_trail: Maximum trail (cap)
        log_scale: How aggressively trail widens

    Returns:
        Trail percentage to use
    """
    if profit_pct <= 0:
        return base_trail

    # Logarithmic scaling: trail = base + scale * ln(1 + profit/10)
    log_component = log_scale * math.log1p(profit_pct / 10)
    trail = base_trail + log_component

    return min(trail, max_trail)


# Optional vLLM import (may not be installed)
try:
    from Fast_Swarm.local_agents.shared.vllm_client import VLLMAIZoneHandler

    HAS_VLLM = True
except ImportError:
    HAS_VLLM = False


# =============================================================================
# Trading Costs by Liquidity Tier
# =============================================================================
# RISK-7: Unified cost model.  Tier classification and trading-cost
# calculation are imported from Backtest.Services.backtest_service at
# the top of this file.  Re-exported for backward compatibility.

ASSET_TIERS = {
    "tier1": TIER1_ASSETS,
    "tier2": TIER2_ASSETS,
    "tier3": TIER3_ASSETS,
}


# =============================================================================
# Backtest Configuration
# =============================================================================


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""

    # Trade parameters (can be overridden by agent traits)
    max_position_pct: float = 0.05  # 5% default position size
    default_stop_loss_pct: float = 0.10  # 10% stop loss
    default_take_profit_pct: float = 0.25  # 25% take profit
    _max_hold_candles: int = 168

    # Exit strategy configuration
    exit_strategy: ExitStrategy = ExitStrategy.FIXED

    # Accumulation mode - for high-conviction assets (BTC, ETH, SOL)
    # When enabled: no stop loss, unlimited capital, only exit on profit or end of data
    accumulation_mode: bool = False
    accumulation_assets: set = field(default_factory=lambda: ACCUMULATION_ASSETS)
    unlimited_capital: bool = True  # Can open new positions while others are underwater
    trailing_stop_pct: float = 3.0  # For TRAILING_* strategies
    breakeven_trigger_pct: float = 5.0  # For BREAKEVEN_TRAIL

    # Scaled exit levels (for SCALED_OUT strategy)
    # List of (profit_pct_of_target, exit_size_pct) tuples
    scaled_exit_levels: list[tuple] = field(
        default_factory=lambda: [
            (0.25, 25),  # Exit 25% of position at 25% of TP
            (0.50, 25),  # Exit 25% at 50% of TP
            (0.75, 25),  # Exit 25% at 75% of TP
            # Remaining 25% at full TP or SL
        ]
    )

    # ATR multiplier for ATR_TRAIL
    atr_multiplier: float = 2.0

    # Legacy aliases for compatibility
    @property
    def stop_loss_pct(self) -> float:
        return -self.default_stop_loss_pct * 100

    @property
    def take_profit_pct(self) -> float:
        return self.default_take_profit_pct * 100

    # Minimum confidence to enter
    min_confidence: float = 0.3

    # Data parameters
    min_candles_warmup: int = 50
    timeframe: str = "1h"

    # Accumulation assets (BTC/ETH/SOL) have no stop-loss.
    # Exits come from bear protection (defensive_trigger) and
    # regime-based position sizing, not from a drawdown cap.
    # See bear_protection_service.py and _check_intra_bar_exit.
    ACCUMULATION_MAX_DRAWDOWN_PCT: float = 0.0

    # Cost modeling
    include_costs: bool = True

    # Bear protection: block entries and force-exit non-BTC positions when
    # close_acceleration_zscore < -1.5 AND adx_14_jerk_zscore < -0.5.
    # OFF by default (evolution backtests test raw pattern performance).
    # ON for Crucible (simulates live trading conditions).
    apply_bear_protection: bool = False

    @classmethod
    def from_traits(cls, traits: AgentTraits) -> BacktestConfig:
        """Create config from agent traits."""
        from Fast_Swarm.local_agents.core.traits import (
            calculate_max_hold_duration_ms,
            calculate_position_size,
            calculate_stop_loss_distance,
            calculate_take_profit_distance,
        )

        # Convert trait values to trading parameters
        position_size = calculate_position_size(traits.risk_tolerance)
        stop_loss = calculate_stop_loss_distance(traits.stop_loss_tightness)
        take_profit = calculate_take_profit_distance(traits.profit_target_greed)

        # Convert hold duration (ms) to candles (assume 1h)
        hold_ms = calculate_max_hold_duration_ms(traits.hold_duration_bias)
        _max_hold_candles = max(1, int(hold_ms / 3_600_000))

        return cls(
            max_position_pct=position_size,
            default_stop_loss_pct=stop_loss,
            default_take_profit_pct=take_profit,
            _max_hold_candles=_max_hold_candles,
            min_confidence=traits.min_threshold,
        )


# =============================================================================
# Trade State
# =============================================================================


@dataclass
class OpenTrade:
    """State of an open trade."""

    trade_id: str
    agent_id: str
    pattern_id: str
    asset: str
    direction: str
    entry_price: float
    entry_timestamp: int
    entry_confidence: float
    decision_zone: str
    ai_consulted: bool
    ai_decision: str | None
    position_size_pct: float

    # MFE/MAE tracking
    mfe_pct: float = 0.0
    mae_pct: float = 0.0
    mfe_price: float = 0.0
    mae_price: float = 0.0
    candles_held: int = 0

    # Trailing stop tracking
    peak_price: float = 0.0  # Best price in our favor
    trailing_stop_price: float = 0.0  # Current trailing stop level
    breakeven_activated: bool = False  # For BREAKEVEN_TRAIL

    # Scaled exit tracking
    position_remaining_pct: float = 100.0  # How much position is left
    scaled_exits_completed: int = 0  # How many partial exits done
    scaled_tiers_hit: set | None = None  # Which SCALED_OUT tiers have fired
    scaled_exit_remaining: float = 1.0  # Fraction of position still open (0.0-1.0)

    def update_mfe_mae(self, current_price: float):
        """Update MFE/MAE based on current price."""
        # GUARD: Protect against zero entry price (CRASH-003)
        if self.entry_price <= 0:
            return
        if self.direction == "long":
            current_pnl = ((current_price - self.entry_price) / self.entry_price) * 100
        else:
            current_pnl = ((self.entry_price - current_price) / self.entry_price) * 100

        if current_pnl > self.mfe_pct:
            self.mfe_pct = current_pnl
            self.mfe_price = current_price

        if current_pnl < self.mae_pct:
            self.mae_pct = current_pnl
            self.mae_price = current_price

    def update_trailing_stop(
        self,
        current_price: float,
        trail_pct: float,
        config: BacktestConfig,
    ) -> bool:
        """
        Update trailing stop based on current price and exit strategy.

        Args:
            current_price: Current market price.
            trail_pct: Trail percentage to use.
            config: Backtest configuration.

        Returns:
            True if trailing stop was triggered.
        """
        # GUARD: Protect against zero entry price (CRASH-003)
        if self.entry_price <= 0:
            return False
        # Calculate current PnL
        if self.direction == "long":
            current_pnl_pct = ((current_price - self.entry_price) / self.entry_price) * 100
        else:
            current_pnl_pct = ((self.entry_price - current_price) / self.entry_price) * 100

        # Update peak price (best price in our favor)
        if self.direction == "long":
            if current_price > self.peak_price:
                self.peak_price = current_price
        else:
            if self.peak_price == 0 or current_price < self.peak_price:
                self.peak_price = current_price

        # For DYNAMIC_TRAIL, calculate trail based on profit
        if config.exit_strategy == ExitStrategy.DYNAMIC_TRAIL:
            trail_pct = calculate_dynamic_trail(current_pnl_pct)

        # For BREAKEVEN_TRAIL, check if we should activate breakeven
        if (
            config.exit_strategy == ExitStrategy.BREAKEVEN_TRAIL
            and current_pnl_pct >= config.breakeven_trigger_pct
            and not self.breakeven_activated
        ):
            self.breakeven_activated = True
            # Set stop to entry + tiny buffer
            if self.direction == "long":
                self.trailing_stop_price = self.entry_price * 1.001
            else:
                self.trailing_stop_price = self.entry_price * 0.999

        # Calculate new trailing stop level
        if self.direction == "long":
            new_stop = self.peak_price * (1 - trail_pct / 100)
            # Only ratchet up, never down
            if new_stop > self.trailing_stop_price:
                self.trailing_stop_price = new_stop
            # Check if triggered
            return current_price <= self.trailing_stop_price and self.trailing_stop_price > 0
        else:
            new_stop = self.peak_price * (1 + trail_pct / 100)
            # Only ratchet down for shorts, never up
            if self.trailing_stop_price == 0 or new_stop < self.trailing_stop_price:
                self.trailing_stop_price = new_stop
            # Check if triggered
            return current_price >= self.trailing_stop_price and self.trailing_stop_price > 0


# =============================================================================
# Local Backtest Engine
# =============================================================================


# Bear-protection regime constants (mirrored from BearProtectionService)
_BP_ZSCORE_W = 21
_BP_ACC_DEF = -1.5    # acc z-score threshold for DEFENSIVE
_BP_JERK_DEF = -0.5   # adx-jerk z-score threshold for DEFENSIVE
_BP_VEL_AGG = -0.5    # vel z-score threshold for AGGRESSIVE
_BP_ACC_AGG = 1.5     # acc z-score threshold for AGGRESSIVE
_BP_MAX_NEUTRAL = 0.65
_BP_MAX_AGGRESSIVE = 0.90


def _compute_bear_regime_arr(
    close_arr: np.ndarray,
    adx_14_arr: np.ndarray | None,
) -> np.ndarray:
    """Pre-compute per-candle max-position multiplier from motion derivatives.

    Returns float array of same length as close_arr:
      0.0  = DEFENSIVE (block entries, force-exit non-BTC)
      0.65 = NEUTRAL   (normal sizing)
      0.90 = AGGRESSIVE (larger sizing)

    Uses 1h-only (single-TF) thresholds since the Crucible runs one TF at a time.
    """
    n = len(close_arr)
    result = np.full(n, _BP_MAX_NEUTRAL)

    # --- price derivatives ---
    raw_vels = np.empty(n)
    raw_vels[:] = np.nan
    raw_vels[1:] = np.diff(close_arr)

    raw_accs = np.empty(n)
    raw_accs[:] = np.nan
    raw_accs[2:] = np.diff(raw_vels[1:])

    raw_jerks = np.empty(n)
    raw_jerks[:] = np.nan
    raw_jerks[3:] = np.diff(raw_accs[2:])

    # --- ADX jerk derivatives ---
    adx_jerks: np.ndarray | None = None
    if adx_14_arr is not None:
        _adx = np.array(adx_14_arr, dtype=float)  # coerce None/NaN to float NaN
        _av = np.empty(n); _av[:] = np.nan
        _adx_diff = np.diff(_adx)
        _adx_diff = np.where(np.isfinite(_adx[:-1]) & np.isfinite(_adx[1:]), _adx_diff, np.nan)
        _av[1:] = _adx_diff
        _aa = np.empty(n); _aa[:] = np.nan
        _av_diff = np.diff(_av[1:])
        _av_diff = np.where(np.isfinite(_av[1:-1]) & np.isfinite(_av[2:]), _av_diff, np.nan)
        _aa[2:] = _av_diff
        adx_jerks = np.empty(n); adx_jerks[:] = np.nan
        _aa_diff = np.diff(_aa[2:])
        _aa_diff = np.where(np.isfinite(_aa[2:-1]) & np.isfinite(_aa[3:]), _aa_diff, np.nan)
        adx_jerks[3:] = _aa_diff

    # Rolling z-scores — need _BP_ZSCORE_W prior values in the window
    for i in range(_BP_ZSCORE_W + 2, n):
        # --- acc z-score ---
        acc_win = raw_accs[i - _BP_ZSCORE_W:i]
        if np.any(np.isnan(acc_win)):
            continue
        acc_mu = np.mean(acc_win)
        acc_sigma = np.std(acc_win, ddof=1)
        if acc_sigma == 0:
            acc_z = 0.0
        else:
            acc_z = (raw_accs[i] - acc_mu) / acc_sigma

        # --- vel z-score (for AGGRESSIVE) ---
        vel_win = raw_vels[i - _BP_ZSCORE_W:i]
        if not np.any(np.isnan(vel_win)):
            vel_mu = np.mean(vel_win)
            vel_sigma = np.std(vel_win, ddof=1)
            vel_z = (raw_vels[i] - vel_mu) / vel_sigma if vel_sigma != 0 else 0.0
        else:
            vel_z = None

        # --- adx jerk z-score (primary); fall back to price jerk when ADX is unavailable ---
        jerk_z: float | None = None
        if adx_jerks is not None:
            jerk_win = adx_jerks[i - _BP_ZSCORE_W:i]
            if not np.any(np.isnan(jerk_win)):
                jerk_mu = np.mean(jerk_win)
                jerk_sigma = np.std(jerk_win, ddof=1)
                jerk_z = (adx_jerks[i] - jerk_mu) / jerk_sigma if jerk_sigma != 0 else 0.0

        if jerk_z is None:
            # ADX unavailable — use price jerk as fallback signal
            pjerk_win = raw_jerks[i - _BP_ZSCORE_W:i]
            if not np.any(np.isnan(pjerk_win)) and not np.isnan(raw_jerks[i]):
                pjerk_mu = np.mean(pjerk_win)
                pjerk_sigma = np.std(pjerk_win, ddof=1)
                jerk_z = (raw_jerks[i] - pjerk_mu) / pjerk_sigma if pjerk_sigma != 0 else 0.0

        # --- classify ---
        if jerk_z is not None and acc_z < _BP_ACC_DEF and jerk_z < _BP_JERK_DEF:
            result[i] = 0.0  # DEFENSIVE
        elif vel_z is not None and vel_z < _BP_VEL_AGG and acc_z > _BP_ACC_AGG:
            result[i] = _BP_MAX_AGGRESSIVE  # AGGRESSIVE

    return result


class LocalBacktestEngine:
    """
    Backtest engine that runs agents against real OHLCV data.

    Implements the BacktestEngine protocol from evolution.py.
    """

    def __init__(
        self,
        loader: OHLCVLoader | None = None,
        config: BacktestConfig | None = None,
        patterns: dict[str, dict] | None = None,
        ai_zone_mode: AIZoneMode = AIZoneMode.SKIP,
        ai_zone_handler: AIZoneHandler | None = None,
        preloaded_candles: dict[str, pd.DataFrame] | None = None,
        use_fast_inference: bool = True,
    ):
        self.loader = loader or OHLCVLoader()
        self.default_config = config or BacktestConfig()
        self.patterns = patterns or {}
        self.preloaded_candles = preloaded_candles or {}
        self.use_fast_inference = use_fast_inference
        self.apply_bear_protection: bool = False

        if use_fast_inference:
            self.fast_engine = FastDecisionEngine()
            self.ai_zone_handler = None
        else:
            self.fast_engine = None
            if ai_zone_handler:
                self.ai_zone_handler = ai_zone_handler
            elif ai_zone_mode == AIZoneMode.VLLM:
                if not HAS_VLLM:
                    self.ai_zone_handler = AIZoneHandler(mode=AIZoneMode.SKIP)
                else:
                    self.ai_zone_handler = VLLMAIZoneHandler()
            else:
                self.ai_zone_handler = AIZoneHandler(mode=ai_zone_mode)

    def set_patterns(self, patterns: dict[str, dict]):
        """Set pattern definitions."""
        self.patterns = patterns

    def run(
        self,
        agent: AgentRecord,
        dataset: dict | None = None,
    ) -> list[TradeRecord]:
        """
        Run backtest for an agent.

        This is the main entry point called by the evolution system.

        Args:
            agent: Agent to backtest.
            dataset: Optional dataset config (asset, timeframe, date range).

        Returns:
            List of TradeRecords.
        """
        from dataclasses import fields as dataclass_fields

        known_fields = {f.name for f in dataclass_fields(AgentTraits)}
        filtered_traits = {k: v for k, v in agent.traits.items() if k in known_fields}
        traits = AgentTraits(**filtered_traits)
        config = BacktestConfig.from_traits(traits)
        if self.apply_bear_protection:
            config.apply_bear_protection = True
        agent_patterns = self._get_agent_patterns(agent)
        if not agent_patterns:
            return []
        if dataset:
            assets = dataset.get("assets", ["BTC"])
            timeframe = dataset.get("timeframe", "1h")
            start_ts = dataset.get("start_ts")
            end_ts = dataset.get("end_ts")
        else:
            assets = ["BTC", "ETH"]
            timeframe = "1h"
            start_ts = None
            end_ts = None
        all_trades = []
        for asset in assets:
            trades = self._backtest_asset(
                agent=agent, traits=traits, patterns=agent_patterns,
                asset=asset, timeframe=timeframe,
                start_ts=start_ts, end_ts=end_ts, config=config,
            )
            all_trades.extend(trades)
        return all_trades

    def _get_agent_patterns(self, agent: AgentRecord) -> list[dict]:
        """Get pattern definitions for an agent.

        Uses agent's stored pattern COPIES if available (new format).
        Falls back to looking up by pattern_id in self.patterns (legacy).
        """
        patterns = []

        # Prefer agent's stored pattern copies (new format)
        if hasattr(agent, "pattern_copies") and agent.pattern_copies:
            for pattern in agent.pattern_copies:
                pattern_copy = pattern.copy()
                pattern_id = pattern_copy.get("pattern_id", "")
                # Apply agent's pattern weight if not already set
                if "weight" not in pattern_copy:
                    weight = agent.pattern_weights.get(pattern_id, 1.0) if agent.pattern_weights else 1.0
                    pattern_copy["weight"] = weight
                patterns.append(pattern_copy)
            return patterns

        # Fallback: Look up patterns by ID (legacy agents without copies)
        for pattern_id in agent.pattern_ids:
            if pattern_id in self.patterns:
                pattern = self.patterns[pattern_id].copy()
                pattern["pattern_id"] = pattern_id
                # Apply agent's pattern weight
                weight = agent.pattern_weights.get(pattern_id, 1.0) if agent.pattern_weights else 1.0
                pattern["weight"] = weight
                patterns.append(pattern)

        return patterns

    def _backtest_asset(
        self,
        agent: AgentRecord,
        traits: AgentTraits,
        patterns: list[dict],
        asset: str,
        timeframe: str,
        start_ts: int | None,
        end_ts: int | None,
        config: BacktestConfig,
        precomputed_window: PrecomputedWindow | None = None,
    ) -> list[TradeRecord]:
        """Run backtest for a single asset.

        When precomputed_window is provided, skips DataFrame loading and
        numpy extraction entirely — uses pre-extracted arrays directly.
        This is the optimization path for pattern batch testing where
        many patterns run against the same candle data.
        """
        if precomputed_window is not None:
            close_arr = precomputed_window.close_arr
            open_arr = precomputed_window.open_arr
            high_arr = precomputed_window.high_arr
            low_arr = precomputed_window.low_arr
            timestamp_arr = precomputed_window.timestamp_arr
            indicator_arrays = precomputed_window.indicator_arrays
            n_candles = precomputed_window.n_candles
            trade_start_idx = precomputed_window.trade_start_idx
            costs_pct = precomputed_window.costs_pct
        else:
            WARMUP_CANDLES = 200
            tf_ms = {"1m": 60000, "5m": 300000, "15m": 900000, "1h": 3600000, "4h": 14400000, "1d": 86400000}
            warmup_ms = WARMUP_CANDLES * tf_ms.get(timeframe, 3600000)
            warmup_start = (start_ts - warmup_ms) if start_ts else None

            cache_key = f"{asset}_{timeframe}"
            if cache_key in self.preloaded_candles:
                candles_df = self.preloaded_candles[cache_key]
                if warmup_start is not None:
                    candles_df = candles_df[candles_df["timestamp"] >= warmup_start]
                if end_ts is not None:
                    candles_df = candles_df[candles_df["timestamp"] <= end_ts]
            else:
                candles_df = self.loader.load_candles(
                    asset=asset,
                    timeframe=timeframe,
                    start_ts=warmup_start,
                    end_ts=end_ts,
                    with_indicators=True,
                )

            if len(candles_df) < config.min_candles_warmup:
                return []

            base_cols = {"timestamp", "open", "high", "low", "close", "volume", "asset", "timeframe"}
            skip_cols = {"regime", "computed_at", "index", "time", "symbol", "timeframe", "exchange", "enriched_at"}
            indicator_cols = [
                c for c in candles_df.columns
                if c not in base_cols and c not in skip_cols
                and candles_df[c].dtype in ["float64", "int64", "float32", "int32"]
            ]
            close_arr = candles_df["close"].to_numpy()
            open_arr = candles_df["open"].to_numpy()
            high_arr = candles_df["high"].to_numpy()
            low_arr = candles_df["low"].to_numpy()
            timestamp_arr = candles_df["timestamp"].to_numpy()
            indicator_arrays = {col: candles_df[col].to_numpy() for col in indicator_cols}
            n_candles = len(candles_df)
            costs_pct = get_trading_costs_pct(asset) if config.include_costs else 0.0
            trade_start_idx = config.min_candles_warmup
            if start_ts is not None:
                for idx in range(len(timestamp_arr)):
                    if int(timestamp_arr[idx]) >= start_ts:
                        trade_start_idx = max(trade_start_idx, idx)
                        break

        # Pre-compute per-candle bear-protection regime (Crucible mode only)
        bear_regime_arr: np.ndarray | None = None
        if config.apply_bear_protection:
            bear_regime_arr = _compute_bear_regime_arr(
                close_arr,
                indicator_arrays.get("adx_14"),
            )

        # Iterate through candles (skip warmup period)
        #
        # EXECUTION MODEL (realistic):
        # - Signal generated on bar i (using close price + indicators)
        # - Entry/exit executed at bar i+1's OPEN price (not bar i's close)
        # - Exception: intra-bar stop-loss triggers are checked against
        #   high/low of the current bar and exit at the stop price
        # - Same-candle re-entry prevented (exit on bar i, entry on bar i+1 earliest)
        # - Accumulation assets capped at ACCUMULATION_MAX_DRAWDOWN_PCT
        #
        trades = []
        open_trade: OpenTrade | None = None

        pending_entry = None  # Signal from bar i, execute at bar i+1's open
        pending_exit = False  # Exit signal from bar i, execute at bar i+1's open
        exited_this_cycle = False  # Prevent same-candle re-entry
        _exit_reason = ""  # Persists exit reason across loop iterations

        for i in range(trade_start_idx, n_candles):
            exited_this_cycle = False  # Reset each bar; only blocks same-bar re-entry
            open_price = float(open_arr[i])
            high_price = float(high_arr[i])
            low_price = float(low_arr[i])
            close_price = float(close_arr[i])
            timestamp = int(timestamp_arr[i])

            # Extract indicators using pre-extracted arrays
            indicators = {"close": close_price}
            for col, arr in indicator_arrays.items():
                val = arr[i]
                if val == val:  # Fast NaN check: NaN != NaN
                    indicators[col] = float(val)

            # --- Bear protection regime (Crucible mode) ---
            # max_position_mult: 0.0=DEFENSIVE, 0.65=NEUTRAL, 0.90=AGGRESSIVE
            bp_max_pos = float(bear_regime_arr[i]) if bear_regime_arr is not None else 1.0
            bp_defensive = bp_max_pos == 0.0

            # Force-exit all positions when DEFENSIVE (signal at bar close
            # → executes at next bar open via pending_exit, same as normal exits)
            if bp_defensive and open_trade is not None:
                pending_exit = True
                _exit_reason = "bear_protection"

            # Cancel any pending entry if DEFENSIVE
            if bp_defensive and pending_entry is not None:
                pending_entry = None

            # --- PHASE 1: Execute pending entry at this bar's open price ---
            if pending_entry is not None and open_trade is None:
                entry_signal = pending_entry
                pending_entry = None
                (pattern_id, confidence, direction, decision_zone, ai_consulted, ai_decision) = entry_signal

                from Fast_Swarm.local_agents.core.traits import calculate_position_size

                position_size = calculate_position_size(traits.risk_tolerance) * bp_max_pos

                open_trade = OpenTrade(
                    trade_id=f"{agent.agent_id}_{pattern_id}_{asset}_{direction}_{timestamp}",
                    agent_id=agent.agent_id,
                    pattern_id=pattern_id,
                    asset=asset,
                    direction=direction,
                    entry_price=open_price,
                    entry_timestamp=timestamp,
                    entry_confidence=confidence,
                    decision_zone=decision_zone,
                    ai_consulted=ai_consulted,
                    ai_decision=ai_decision,
                    position_size_pct=position_size * 100,
                )
                exited_this_cycle = False

            # --- PHASE 2: Execute pending exit at this bar's open price ---
            if pending_exit and open_trade is not None:
                pending_exit = False
                # Check if this is a scaled-out partial exit
                if open_trade.scaled_exit_remaining is not None and open_trade.scaled_exit_remaining > 0.01:
                    portion_closed = 1.0 - open_trade.scaled_exit_remaining
                    num_exit_legs = len(config.scaled_exit_levels) if config.scaled_exit_levels else 1
                    partial_record = self._close_trade(
                        open_trade=open_trade,
                        exit_price=open_price,
                        exit_timestamp=timestamp,
                        exit_reason=_exit_reason if _exit_reason else "condition",
                        costs_pct=costs_pct * num_exit_legs,
                    )
                    partial_record.pnl_pct = partial_record.pnl_pct * portion_closed
                    partial_record.position_size_pct = partial_record.position_size_pct * portion_closed
                    trades.append(partial_record)

                    if open_trade.scaled_exit_remaining <= 0.01:
                        # Final tier closed
                        open_trade = None
                        exited_this_cycle = True
                    else:
                        # Reset scaled_tiers_hit so next tier is detected on next bar
                        exited_this_cycle = False
                else:
                    trade_record = self._close_trade(
                        open_trade=open_trade,
                        exit_price=open_price,
                        exit_timestamp=timestamp,
                        exit_reason=_exit_reason or "condition",
                        costs_pct=costs_pct,
                    )
                    trades.append(trade_record)
                    open_trade = None
                    exited_this_cycle = True

            # --- PHASE 3: Intra-bar stop/TP check (if holding) ---
            if open_trade is not None:
                open_trade.candles_held += 1
                # Update MFE/MAE using high (best for longs) and low (worst)
                if open_trade.direction == "long":
                    open_trade.update_mfe_mae(high_price)
                    open_trade.update_mfe_mae(low_price)
                else:
                    open_trade.update_mfe_mae(low_price)
                    open_trade.update_mfe_mae(high_price)

                intra_exit, intra_reason, intra_price = self._check_intra_bar_exit(
                    open_trade=open_trade,
                    open_price=open_price,
                    high_price=high_price,
                    low_price=low_price,
                    config=config,
                )

                if intra_exit:
                    trade_record = self._close_trade(
                        open_trade=open_trade,
                        exit_price=intra_price,
                        exit_timestamp=timestamp,
                        exit_reason=intra_reason,
                        costs_pct=costs_pct,
                    )
                    trades.append(trade_record)
                    open_trade = None
                    exited_this_cycle = True

            # --- PHASE 4: Evaluate exit CONDITIONS at close (deferred to next bar) ---
            if open_trade is not None:
                should_exit, _check_reason = self._check_exit(
                    open_trade=open_trade,
                    indicators=indicators,
                    current_price=close_price,
                    patterns=patterns,
                    config=config,
                )

                if should_exit:
                    pending_exit = True
                    _exit_reason = _check_reason

            # --- PHASE 5: Evaluate entry at close (deferred to next bar) ---
            if open_trade is None and not exited_this_cycle and pending_entry is None:
                entry_result = self._check_entry(
                    indicators=indicators,
                    patterns=patterns,
                    traits=traits,
                    config=config,
                    recent_trades=trades[-10:] if trades else [],
                    current_timestamp=timestamp,
                )

                if entry_result:
                    pending_entry = entry_result

        # Close any remaining open trade at end of data
        if open_trade:
            if len(close_arr) == 0:
                return trades
            trade_record = self._close_trade(
                open_trade=open_trade,
                exit_price=float(close_arr[-1]),
                exit_timestamp=int(timestamp_arr[-1]),
                exit_reason="end_of_data",
                costs_pct=costs_pct,
            )
            trades.append(trade_record)

        return trades

    def _check_entry(
        self,
        indicators: dict[str, float],
        patterns: list[dict],
        traits: AgentTraits,
        config: BacktestConfig,
        recent_trades: list | None = None,
        current_timestamp: int = 0,
    ) -> tuple[str, float, str, str, bool, str | None] | None:
        """
        Check if any pattern triggers entry.

        Returns:
            Tuple of (pattern_id, confidence, direction, decision_zone, ai_consulted, ai_decision) or None.
        """
        best_match = None
        best_confidence = 0.0

        for pattern in patterns:
            entry_conditions = pattern.get("entry_conditions", pattern.get("conditions", {}))
            if not entry_conditions:
                continue

            result = evaluate_conditions(entry_conditions, indicators, match_threshold=traits.min_threshold)

            if result.matched and result.confidence > best_confidence:
                best_confidence = result.confidence
                best_match = pattern

        if best_match is None:
            return None

        # Check against decision zones
        zone_result = determine_zone(best_confidence, traits)

        if zone_result.zone == DecisionZone.SKIP:
            return None

        # Get pattern info for AI decision
        pattern_id = best_match.get("pattern_id", "unknown")
        pattern_name = best_match.get("name", pattern_id)
        direction = best_match.get("direction", "long")

        ai_consulted = False
        ai_decision = None

        if zone_result.zone == DecisionZone.AI_REFLECT:
            # Use fast inference engine (vLLM) or slow AI handler (Ollama)
            if self.use_fast_inference and self.fast_engine:
                # Calculate recent win rate
                recent_win_rate = 0.5
                if recent_trades:
                    wins = sum(
                        1
                        for t in recent_trades[-10:]
                        if (getattr(t, "pnl_pct", None) or (t.get("pnl_pct", 0) if isinstance(t, dict) else 0)) > 0
                    )
                    total = min(len(recent_trades), 10)
                    recent_win_rate = wins / total if total > 0 else 0.5

                req = DecisionRequest(
                    request_id=f"{pattern_id}_{current_timestamp}",
                    confidence=best_confidence,
                    rsi=indicators.get("rsi_14", indicators.get("RSI_14", 50)),
                    macd=indicators.get("macd_histogram", indicators.get("MACDh_12_26_9", 0)),
                    risk_tolerance=traits.risk_tolerance,
                    entry_aggression=traits.entry_aggression,
                    recent_win_rate=recent_win_rate,
                    pattern_name=pattern_name,
                )
                result = self.fast_engine.decide(req)
                should_trade = result.should_trade
                ai_consulted = not result.cached
                ai_decision = "TAKE" if should_trade else "SKIP"
            else:
                # Use slow AI zone handler (for live trading or when fast disabled)
                recent_trade_dicts = None
                if recent_trades:
                    recent_trade_dicts = []
                    for t in recent_trades:
                        if hasattr(t, "pnl_pct"):
                            recent_trade_dicts.append({"pnl_pct": t.pnl_pct})
                        elif isinstance(t, dict):
                            recent_trade_dicts.append({"pnl_pct": t.get("pnl_pct", 0)})

                traits_dict = {
                    "risk_tolerance": traits.risk_tolerance,
                    "entry_aggression": traits.entry_aggression,
                    "volatility_seeking": traits.volatility_seeking,
                }

                should_trade, _reasoning, ai_consulted = self.ai_zone_handler.decide(
                    confidence=best_confidence,
                    pattern_name=pattern_name,
                    indicators=indicators,
                    traits=traits_dict,
                    recent_trades=recent_trade_dicts,
                )

                if ai_consulted:
                    ai_decision = "TAKE" if should_trade else "SKIP"

            if not should_trade:
                return None

        # Entry approved
        return (pattern_id, best_confidence, direction, zone_result.zone.value, ai_consulted, ai_decision)

    def _is_btc(self, open_trade: OpenTrade) -> bool:
        """Check if this is a pure BTC position (unlimited hold)."""
        asset_upper = open_trade.asset.upper()
        return (
            asset_upper in BTC_ONLY_ASSETS
            or asset_upper.replace("-USD", "").replace("USDT", "").replace("USD", "") == "BTC"
        )

    def _is_accumulation_asset(self, open_trade: OpenTrade, config: BacktestConfig) -> bool:
        asset_upper = open_trade.asset.upper()
        return config.accumulation_mode and (
            asset_upper in ACCUMULATION_ASSETS
            or asset_upper.replace("-USD", "").replace("USDT", "").replace("USD", "") in {"BTC", "ETH", "SOL"}
        )

    def _check_intra_bar_exit(
        self,
        open_trade: OpenTrade,
        open_price: float,
        high_price: float,
        low_price: float,
        config: BacktestConfig,
    ) -> tuple[bool, str, float]:
        """
        Check intra-bar stop-loss and take-profit using OHLC data.

        This handles the case where price moves THROUGH the stop/TP level
        within a single bar. In reality, exchange stop orders trigger when
        the price crosses the level, not when the bar closes.

        Returns:
            Tuple of (should_exit, reason, exit_price).
        """
        if open_trade.entry_price <= 0:
            return True, "invalid_entry_price", open_price

        entry = open_trade.entry_price
        is_btc = self._is_btc(open_trade)
        is_acc = self._is_accumulation_asset(open_trade, config)

        if open_trade.direction == "long":
            # BTC/accumulation: no stop-loss. Exits via bear protection
            # (defensive_trigger) and regime-based position sizing only.
            if is_btc:
                pass  # intentional: patient capital
            elif is_acc:
                pass  # intentional: patient capital
            else:
                # Normal stop-loss: check if bar's low crossed the stop
                stop_price = entry * (1 - config.default_stop_loss_pct)
                if low_price <= stop_price:
                    exit_price = min(stop_price, open_price)
                    return True, "stop_loss", exit_price

            # Take-profit: check if bar's high crossed the TP
            if config.exit_strategy == ExitStrategy.FIXED:
                tp_price = entry * (1 + config.default_take_profit_pct)
                if high_price >= tp_price:
                    exit_price = max(tp_price, open_price)
                    return True, "take_profit", exit_price

            # Trailing stop intra-bar check
            if config.exit_strategy in (
                ExitStrategy.TRAILING_2PCT,
                ExitStrategy.TRAILING_3PCT,
                ExitStrategy.TRAILING_5PCT,
                ExitStrategy.DYNAMIC_TRAIL,
                ExitStrategy.BREAKEVEN_TRAIL,
            ):
                if open_trade.trailing_stop_price > 0 and low_price <= open_trade.trailing_stop_price:
                    exit_price = min(open_trade.trailing_stop_price, open_price)
                    return True, "trailing_stop", exit_price

        else:  # short
            # BTC/accumulation: no stop-loss. Same as long direction.
            if is_btc:
                pass  # intentional: patient capital
            elif is_acc:
                pass  # intentional: patient capital
            else:
                stop_price = entry * (1 + config.default_stop_loss_pct)
                if high_price >= stop_price:
                    exit_price = max(stop_price, open_price)
                    return True, "stop_loss", exit_price

            if config.exit_strategy == ExitStrategy.FIXED:
                tp_price = entry * (1 - config.default_take_profit_pct)
                if low_price <= tp_price:
                    exit_price = max(tp_price, open_price)
                    return True, "take_profit", exit_price

            if config.exit_strategy in (
                ExitStrategy.TRAILING_2PCT,
                ExitStrategy.TRAILING_3PCT,
                ExitStrategy.TRAILING_5PCT,
                ExitStrategy.DYNAMIC_TRAIL,
                ExitStrategy.BREAKEVEN_TRAIL,
            ):
                if open_trade.trailing_stop_price > 0 and high_price >= open_trade.trailing_stop_price:
                    exit_price = max(open_trade.trailing_stop_price, open_price)
                    return True, "trailing_stop", exit_price

        return False, "", 0.0

    def _check_exit(
        self,
        open_trade: OpenTrade,
        indicators: dict[str, float],
        current_price: float,
        patterns: list[dict],
        config: BacktestConfig,
    ) -> tuple[bool, str]:
        """
        Check if trade should be closed based on indicator conditions.

        NOTE: Hard stop-loss and take-profit are handled by _check_intra_bar_exit
        using OHLC data. This method handles:
        - Trailing stop updates (using close for ratchet, triggers deferred)
        - ATR trailing stop updates
        - Pattern exit conditions (indicator-based)
        - Take-profit for non-FIXED strategies

        Returns:
            Tuple of (should_exit, reason). Exits are deferred to next bar's open.
        """
        if open_trade.entry_price <= 0:
            return True, "invalid_entry_price"

        if open_trade.direction == "long":
            pnl_pct = ((current_price - open_trade.entry_price) / open_trade.entry_price) * 100
        else:
            pnl_pct = ((open_trade.entry_price - current_price) / open_trade.entry_price) * 100

        # Handle trailing stop strategies (update ratchet, trigger deferred)
        if config.exit_strategy in (
            ExitStrategy.TRAILING_2PCT,
            ExitStrategy.TRAILING_3PCT,
            ExitStrategy.TRAILING_5PCT,
            ExitStrategy.DYNAMIC_TRAIL,
            ExitStrategy.BREAKEVEN_TRAIL,
        ):
            if config.exit_strategy == ExitStrategy.TRAILING_2PCT:
                trail_pct = 2.0
            elif config.exit_strategy == ExitStrategy.TRAILING_3PCT:
                trail_pct = 3.0
            elif config.exit_strategy == ExitStrategy.TRAILING_5PCT:
                trail_pct = 5.0
            elif config.exit_strategy == ExitStrategy.DYNAMIC_TRAIL:
                trail_pct = calculate_dynamic_trail(pnl_pct)
            elif config.exit_strategy == ExitStrategy.BREAKEVEN_TRAIL:
                trail_pct = config.trailing_stop_pct
            else:
                trail_pct = config.trailing_stop_pct

            if open_trade.update_trailing_stop(current_price, trail_pct, config):
                return True, "trailing_stop"

        # ATR-based trailing stop
        if config.exit_strategy == ExitStrategy.ATR_TRAIL:
            atr = indicators.get("atr", indicators.get("atr_14", 0))
            if atr > 0 and current_price > 0:
                trail_distance = atr * config.atr_multiplier
                trail_pct = (trail_distance / current_price) * 100
                if open_trade.update_trailing_stop(current_price, trail_pct, config):
                    return True, "atr_trailing_stop"

        # SCALED_OUT: Partial exits at profit milestones
        # Tracks which milestone tiers have been hit; each tier exits a
        # percentage of the remaining position.  The trade is fully closed
        # only when the final tier fires or the stop-loss hits.
        if config.exit_strategy == ExitStrategy.SCALED_OUT:
            tp_target = config.default_take_profit_pct * 100
            if tp_target > 0:
                for i, (profit_frac, exit_pct) in enumerate(config.scaled_exit_levels):
                    if open_trade.scaled_tiers_hit is None:
                        open_trade.scaled_tiers_hit = set()
                    if i not in open_trade.scaled_tiers_hit and pnl_pct >= tp_target * profit_frac:
                        open_trade.scaled_tiers_hit.add(i)
                        open_trade.scaled_exit_remaining = max(
                            0.0,
                            (open_trade.scaled_exit_remaining or 1.0) - (exit_pct / 100.0),
                        )
                        if open_trade.scaled_exit_remaining <= 0.01:
                            return True, "scaled_out_final"
                        # Record a partial exit via the trade's PnL scaling
                        # The engine tracks remaining size in scaled_exit_remaining
                        return True, f"scaled_out_tier_{i + 1}"

        # ACCUMULATION: No active exit management.
        # Accumulation-mode positions only exit via:
        #   1. ACCUMULATION_MAX_DRAWDOWN_PCT intra-bar stop (handled in _check_intra_bar_exit)
        #   2. End of data / forced close
        # No trailing stop, no take-profit, no pattern exit conditions.
        if config.exit_strategy == ExitStrategy.ACCUMULATION:
            return False, ""

        # Check exit conditions from pattern (only if they're indicator conditions)
        for pattern in patterns:
            if pattern.get("pattern_id") == open_trade.pattern_id:
                exit_conditions = pattern.get("exit_conditions", {})
                param_keys = [
                    "stop_loss_pct",
                    "take_profit_pct",
                    "max_hold_periods",
                    "stop_loss",
                    "take_profit",
                    "timeout_bars",
                ]
                if exit_conditions and not any(k in exit_conditions for k in param_keys):
                    result = evaluate_conditions(exit_conditions, indicators, match_threshold=config.min_confidence)
                    if result.matched:
                        return True, "condition"

        return False, ""

    def _close_trade(
        self,
        open_trade: OpenTrade,
        exit_price: float,
        exit_timestamp: int,
        exit_reason: str,
        costs_pct: float,
    ) -> TradeRecord:
        """Close trade and create TradeRecord."""
        # GUARD: Division by zero protection
        if open_trade.entry_price <= 0:
            print(f"[Engine] WARNING: Invalid entry_price={open_trade.entry_price}, skipping trade")
            gross_pnl = 0.0
        # Calculate PnL
        elif open_trade.direction == "long":
            gross_pnl = ((exit_price - open_trade.entry_price) / open_trade.entry_price) * 100
        else:
            gross_pnl = ((open_trade.entry_price - exit_price) / open_trade.entry_price) * 100

        # Subtract costs
        net_pnl = gross_pnl - costs_pct

        return TradeRecord(
            trade_id=open_trade.trade_id,
            agent_id=open_trade.agent_id,
            pattern_id=open_trade.pattern_id,
            asset=open_trade.asset,
            direction=open_trade.direction,
            entry_price=open_trade.entry_price,
            exit_price=exit_price,
            entry_timestamp=open_trade.entry_timestamp,
            exit_timestamp=exit_timestamp,
            pnl_pct=net_pnl,
            mfe_pct=open_trade.mfe_pct,
            mae_pct=open_trade.mae_pct,
            mfe_price=open_trade.mfe_price,
            mae_price=open_trade.mae_price,
            position_size_pct=open_trade.position_size_pct,
            entry_confidence=open_trade.entry_confidence,
            decision_zone=open_trade.decision_zone,
            ai_consulted=open_trade.ai_consulted,
            ai_decision=open_trade.ai_decision,
            candles_held=open_trade.candles_held,
            fees_pct=costs_pct,
            exit_reason=exit_reason,
        )


# =============================================================================
# MFE/MAE Calculation
# =============================================================================


def calculate_mfe_mae(
    entry_price: float,
    price_history: list[float],
    direction: str,
) -> tuple[float, float]:
    """
    Calculate Maximum Favorable Excursion and Maximum Adverse Excursion.

    Args:
        entry_price: Trade entry price.
        price_history: List of prices during trade.
        direction: 'long' or 'short'.

    Returns:
        Tuple of (mfe_pct, mae_pct).
    """
    if not price_history or entry_price <= 0:
        return 0.0, 0.0

    if direction == "long":
        best_price = max(price_history)
        worst_price = min(price_history)
        mfe = (best_price - entry_price) / entry_price * 100
        mae = (worst_price - entry_price) / entry_price * 100
    else:  # short
        best_price = min(price_history)
        worst_price = max(price_history)
        mfe = (entry_price - best_price) / entry_price * 100
        mae = (entry_price - worst_price) / entry_price * 100

    return mfe, mae


# =============================================================================
# Convenience Functions
# =============================================================================


def create_backtest_engine(
    patterns: dict[str, dict] | None = None,
    db_path: str | None = None,
    ai_zone_mode: AIZoneMode = AIZoneMode.SKIP,
) -> LocalBacktestEngine:
    """
    Create a configured backtest engine.

    Args:
        patterns: Pattern definitions.
        db_path: Path to OHLCV database.
        ai_zone_mode: Mode for AI_REFLECT zone (SKIP, HEURISTIC, LLM).

    Returns:
        Configured LocalBacktestEngine.
    """
    loader = OHLCVLoader(db_path=db_path) if db_path else OHLCVLoader()
    return LocalBacktestEngine(
        loader=loader,
        patterns=patterns or {},
        ai_zone_mode=ai_zone_mode,
    )


def run_quick_backtest(
    agent: AgentRecord,
    patterns: dict[str, dict],
    asset: str = "BTC",
    timeframe: str = "1h",
) -> list[TradeRecord]:
    """
    Run a quick backtest for development/testing.

    Args:
        agent: Agent to backtest.
        patterns: Pattern definitions.
        asset: Asset to backtest on.
        timeframe: Candle timeframe.

    Returns:
        List of TradeRecords.
    """
    engine = create_backtest_engine(patterns=patterns)

    return engine.run(
        agent=agent,
        dataset={
            "assets": [asset],
            "timeframe": timeframe,
        },
    )
