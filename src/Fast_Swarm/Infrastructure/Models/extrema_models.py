from datetime import datetime

from sqlalchemy import BigInteger, Column, DateTime
from sqlmodel import Field, SQLModel


class LocalExtremum(SQLModel, table=True):
    """
    One row per detected local minimum or maximum on a single timeframe.

    Child rows in local_extrema_pct and local_extrema_slope carry the
    per-window ranking metrics; query them with EXISTS or the pivot views
    defined in migration 011.
    """

    __tablename__ = "local_extrema"
    __table_args__ = ({"extend_existing": True},)

    id: int | None = Field(default=None, primary_key=True)

    asset: str = Field(index=True)
    timeframe: str                          # '1m','5m','15m','30m','1h','4h','1d'
    ts: datetime = Field(                   # candle open time (UTC)
        sa_column=Column(DateTime(timezone=True), nullable=False)
    )
    kind: str                               # 'min' | 'max'
    value: float                            # close price at the pivot

    # Consecutive same-direction closes immediately leading into / out of pivot.
    run_before: int = Field(default=0)
    run_after: int | None = None            # None when too close to series end

    # run_before only (lookahead-safe). run_after fills in retrospectively for analysis.
    level_of_extremity: int | None = None

    # Stage 1 — L1 confluence (within a single asset, across timeframes).
    # largest_tf: the highest TF also showing a reversal at this timestamp.
    # l1_confluence: count of TFs with reversal within the largest_tf window.
    largest_tf: str | None = None
    l1_confluence: int | None = None

    # Stage 2 — slopes and theoretical trade value.
    # price_distance: next_opposite_extremum.value - this.value (+ = long profit).
    price_distance: float | None = None
    price_distance_pct: float | None = None     # price_distance / value
    next_extremum_id: int | None = None         # soft FK to local_extrema.id

    # Stage 3/4 — cross-asset confluence.
    # l2_confluence: sum of l1_confluence across all assets at this temporal position.
    # l3_confluence: l2_confluence * count(assets with l1_confluence > 1).
    l2_confluence: int | None = None
    l3_confluence: int | None = None

    # Enrichment pipeline stage reached (0=detected, 1=L1, 2=slopes, 3=L2, 4=L3, 5=full).
    enrich_stage: int = Field(default=0)

    computed_at: datetime = Field(default_factory=datetime.utcnow)


class LocalExtremumPct(SQLModel, table=True):
    """
    Percentile bands -- one row per (extremum, src_tf, direction, window).

    src_tf = parent timeframe  =>  same-TF band (e.g. 4h extremum, 4h candles)
    src_tf = sub-TF label      =>  cross-TF band (e.g. 4h extremum, 30m candles)

    above = fraction of candles in the segment strictly above extremum value
    below = fraction of candles in the segment strictly below extremum value

    window is a bar count in terms of the PARENT timeframe (not src_tf).
    For cross-TF rows: window=8 on a 4h parent with src_tf='30m' covers
    8 * 8 = 64 thirty-minute candles.
    """

    __tablename__ = "local_extrema_pct"
    __table_args__ = ({"extend_existing": True},)

    extremum_id: int = Field(sa_column=Column(BigInteger, primary_key=True))
    src_tf: str = Field(primary_key=True)       # see above
    direction: str = Field(primary_key=True)    # 'before' | 'after'
    window: int = Field(primary_key=True)       # power of 2 (e.g. 2,4,8,...)
    above: float
    below: float


class LocalExtremumSlope(SQLModel, table=True):
    """
    Linear regression slopes -- one row per (extremum, direction, window).

    slope is the OLS slope normalized by the extremum value (%/candle),
    making it comparable across assets and price levels.

    r_squared measures goodness of fit; values near 1.0 indicate a clean
    linear trend; near 0 indicates choppy / random movement.

    Positive slope_before + negative slope_after => classic MAX reversal.
    Large |slope| at small window => sharp move; at large window => sustained trend.
    """

    __tablename__ = "local_extrema_slope"
    __table_args__ = ({"extend_existing": True},)

    extremum_id: int = Field(sa_column=Column(BigInteger, primary_key=True))
    direction: str = Field(primary_key=True)    # 'before' | 'after'
    window: int = Field(primary_key=True)       # power of 2
    slope: float
    r_squared: float | None = None
