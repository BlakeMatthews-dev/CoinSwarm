"""
Trading Models - Enums and data classes for the trading system.

Three trading modes:
1. PAPER_ONLY - Simulated trades only, no real execution
2. APPROVAL - Paper trades queue for user approval, execute as limit orders when approved
                Bear protection exits auto-execute without approval
3. FULL_AUTO - Auto-execute all trades as limit orders, with override capability
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from sqlalchemy import Column, DateTime
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel


class TradingMode(Enum):
    """Trading execution modes."""

    PAPER_ONLY = "paper_only"  # Simulated only
    APPROVAL = "approval"  # Requires user approval (except bear protection)
    FULL_AUTO = "full_auto"  # Auto-execute with override capability


class SignalType(Enum):
    """Types of trading signals."""

    ENTRY_LONG = "entry_long"
    ENTRY_SHORT = "entry_short"
    EXIT_NORMAL = "exit_normal"
    EXIT_BEAR_PROTECTION = "exit_bear_protection"  # Auto-executes in APPROVAL mode
    EXIT_STOP_LOSS = "exit_stop_loss"
    EXIT_TAKE_PROFIT = "exit_take_profit"


class ApprovalStatus(Enum):
    """Status of trades pending approval."""

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    AUTO_EXECUTED = "auto_executed"  # Bear protection bypassed approval


@dataclass
class PendingTrade:
    """A trade waiting for user approval."""

    trade_id: str
    agent_id: str
    agent_name: str
    symbol: str
    side: str  # "long" or "short"
    signal_type: SignalType
    suggested_price: float
    size: float
    size_usd: float
    reason: str  # Why the agent wants this trade
    pattern_id: str | None = None
    pattern_name: str | None = None
    regime: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    expires_at: datetime | None = None  # Auto-reject after this time
    status: ApprovalStatus = ApprovalStatus.PENDING
    approval_time: datetime | None = None
    limit_price: float | None = None  # Price for limit order when approved
    entry_signals: dict[str, Any] | None = None

    def is_bear_protection(self) -> bool:
        """Check if this is a bear protection exit (auto-execute)."""
        return self.signal_type == SignalType.EXIT_BEAR_PROTECTION

    def is_expired(self) -> bool:
        """Check if approval window has expired."""
        if self.expires_at is None:
            return False
        return datetime.now(UTC) > self.expires_at


@dataclass
class TradingConfig:
    """Configuration for an agent's trading session."""

    agent_id: str
    mode: TradingMode = TradingMode.PAPER_ONLY
    symbols: list[str] = field(default_factory=lambda: ["BTC-USDT"])
    initial_balance: float = 10000.0

    # Limit order settings
    limit_buffer_pct: float = 0.001  # 0.1% buffer from suggested price (fraction; 0.001 = 0.1%)
    order_expiry_hours: int = 24  # Cancel unfilled orders after this

    # Approval settings (for APPROVAL mode)
    approval_timeout_minutes: int = 60  # Auto-reject pending trades after this
    bear_protection_auto_execute: bool = True  # Always true - bear exits bypass approval

    # Risk limits
    max_position_pct: float = 0.25  # Max 25% of balance per position
    max_daily_trades: int = 10


@dataclass
class ExecutionResult:
    """Result of executing a trade on the exchange."""

    success: bool
    order_id: str | None = None
    fill_price: float | None = None
    fill_size: float | None = None
    slippage_pct: float | None = None
    fees: float | None = None
    error: str | None = None
    exchange_response: dict | None = None


class LiveTradingSession(SQLModel, table=True):
    """Persists live trading session state across restarts."""

    __tablename__ = "live_trading_sessions"
    __table_args__ = ({"extend_existing": True},)

    id: int | None = Field(default=None, primary_key=True)
    agent_id: str = Field(index=True)
    status: str = Field(default="active")
    symbols: list = Field(default_factory=list, sa_column=Column(JSONB))
    total_pnl: float = Field(default=0.0)
    peak_equity: float = Field(default=0.0)
    started_at: datetime | None = Field(
        default_factory=lambda: datetime.now(UTC),
        sa_column=Column(DateTime(timezone=True)),
    )
    updated_at: datetime | None = Field(
        default_factory=lambda: datetime.now(UTC),
        sa_column=Column(DateTime(timezone=True)),
    )


class PaperTradingSession(SQLModel, table=True):
    """Persists paper trading session state across restarts."""

    __tablename__ = "paper_trading_sessions"
    __table_args__ = ({"extend_existing": True},)

    id: int | None = Field(default=None, primary_key=True)
    agent_id: str = Field(unique=True, index=True)
    agent_name: str = ""
    initial_balance: float = 10000.0
    current_balance: float = 10000.0
    symbols: str = "[]"  # JSON list
    trades_count: int = 0
    total_pnl: float = 0.0
    paused: bool = False
    peak_balance: float | None = None
    # 'active'        -- agent can open new positions AND manage existing exits
    # 'winding_down'  -- swapped out by live roster; no NEW entries, exits still run
    # 'closed'        -- terminated, no longer trading (transient before deletion)
    state: str = Field(default="active")
    started_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    updated_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))


class PendingTradeDB(SQLModel, table=True):
    """Persists pending trades to database for crash recovery."""

    __tablename__ = "pending_trades"
    __table_args__ = ({"extend_existing": True},)

    trade_id: str = Field(primary_key=True)
    agent_id: str = Field(index=True)
    agent_name: str = ""
    symbol: str = ""
    side: str = ""
    signal_type: str = ""
    suggested_price: float = 0.0
    size: float = 0.0
    size_usd: float = 0.0
    reason: str = ""
    pattern_id: str | None = None
    pattern_name: str | None = None
    regime: str | None = None
    status: str = "pending"
    created_at: datetime | None = Field(
        default_factory=lambda: datetime.now(UTC),
        sa_column=Column(DateTime(timezone=True)),
    )
    updated_at: datetime | None = Field(
        default_factory=lambda: datetime.now(UTC),
        sa_column=Column(DateTime(timezone=True)),
    )
    expires_at: datetime | None = Field(default=None, sa_column=Column(DateTime(timezone=True)))
    trade_data: dict = Field(default_factory=dict, sa_column=Column(JSONB))
