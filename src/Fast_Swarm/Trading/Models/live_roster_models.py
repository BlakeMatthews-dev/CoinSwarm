"""Live roster models — source-of-truth and history tables for the hourly
roster-sync pipeline.

Three tables:
- LiveRosterCurrent: 1 row per template currently picked, with state
  ('active' or 'winding_down'). Single source of truth for the paper-trading
  loop.
- LiveRosterHistory: hourly snapshots of what was picked (1 row per
  template per hour), with full EA + composite scores and regime context.
  Hypertable for time-series analysis.
- RegimeObservation: hourly regime-detection results (probabilities,
  BearProtection state, per-asset scores, derivatives). Hypertable.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import Column, DateTime, Numeric, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel


class LiveRosterCurrent(SQLModel, table=True):
    """Current paper-trading roster, one row per template_id picked.

    Templates are cloned into per-template Agent rows for paper trading
    (so 3 frozen-moment templates from the same source agent run as 3
    parallel paper traders). The clone's agent_id is stored here.
    """

    __tablename__ = "live_roster_current"
    __table_args__ = ({"extend_existing": True},)

    template_id: str = Field(primary_key=True)
    source_agent_id: str = Field(index=True)  # the original agent the template was frozen from
    clone_agent_id: str = Field(index=True)  # the clone Agent row that actually paper-trades
    # 'active'        -- entries + exits both run
    # 'winding_down'  -- entries blocked, exits still run; row stays until
    #                    open positions are all closed naturally
    state: str = Field(default="active", index=True)
    # 'kneedle' | 'autopick' | 'static' | 'manual'
    picked_reason: str = Field(default="kneedle")
    picked_at: datetime = Field(sa_column=Column(DateTime(timezone=True)))
    ea_score: float | None = Field(default=None, sa_column=Column(Numeric(18, 4)))
    ea_x_fitness: float | None = Field(default=None, sa_column=Column(Numeric(18, 4)))
    updated_at: datetime = Field(sa_column=Column(DateTime(timezone=True)))


class LiveRosterHistory(SQLModel, table=True):
    """Hourly snapshots: 1 row per picked template per snapshot."""

    __tablename__ = "live_rosters_history"
    __table_args__ = ({"extend_existing": True},)

    id: int | None = Field(default=None, primary_key=True)
    snapshot_at: datetime = Field(sa_column=Column(DateTime(timezone=True), index=True))
    template_id: str = Field(index=True)
    agent_id: str
    rank: int  # 1-indexed rank in this snapshot's roster
    picked_reason: str
    ea_score: float | None = Field(default=None, sa_column=Column(Numeric(18, 4)))
    ea_x_fitness: float | None = Field(default=None, sa_column=Column(Numeric(18, 4)))
    regime_snapshot: dict[str, Any] = Field(default={}, sa_column=Column(JSONB))


class RegimeObservation(SQLModel, table=True):
    """Hourly regime-detection observations."""

    __tablename__ = "regime_observations"
    __table_args__ = ({"extend_existing": True},)

    id: int | None = Field(default=None, primary_key=True)
    observed_at: datetime = Field(sa_column=Column(DateTime(timezone=True), index=True))
    btc_price: float | None = Field(default=None, sa_column=Column(Numeric(18, 2)))
    sol_price: float | None = Field(default=None, sa_column=Column(Numeric(18, 2)))
    eth_price: float | None = Field(default=None, sa_column=Column(Numeric(18, 2)))
    bear_protection: str = "NEUTRAL"  # DEFENSIVE | NEUTRAL | AGGRESSIVE
    probabilities: dict[str, float] = Field(default={}, sa_column=Column(JSONB))
    asset_scores: dict[str, Any] = Field(default={}, sa_column=Column(JSONB))
    derivatives: dict[str, Any] = Field(default={}, sa_column=Column(JSONB))


class BearProtectionState(SQLModel, table=True):
    """Single-row table: current sticky bear-protection regime.

    Written by BearStateService every 5 min and on restart recovery.
    Read cheaply (1-row SELECT) by paper and live trading loops each tick.
    Survives container restarts because state is DB-persisted.

    scope is always 'global' - the bear-protection regime is a macro signal
    blended across BTC/SOL/ETH, not per-symbol.
    """

    __tablename__ = "bear_protection_state"
    __table_args__ = ({"extend_existing": True},)

    scope: str = Field(default="global", sa_column=Column(String, primary_key=True))
    regime: str = Field(default="NEUTRAL", sa_column=Column(String, nullable=False))
    regime_since: datetime = Field(sa_column=Column(DateTime(timezone=True), nullable=False))
    raw_regime: str = Field(default="NEUTRAL", sa_column=Column(String, nullable=False))
    triggered_by: str | None = Field(default=None)
    updated_at: datetime = Field(sa_column=Column(DateTime(timezone=True), nullable=False))
