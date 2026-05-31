"""
Unit tests for AgentPaperTradingService.

Tests are organised into five classes matching the service's major
responsibilities:

    TestEvaluatePatterns   — pattern signal evaluation logic
    TestOpenPosition       — position opening, sizing, recording
    TestClosePosition      — P&L calculation, balance update, cleanup
    TestEvaluateAndTrade   — top-level orchestration (defensive trigger, routing)
    TestLifecycle          — start / stop / pause / resume / active-agents

All tests use mocked DB sessions so they run without PostgreSQL.
Tests that need a real DB are marked ``@pytest.mark.requires_db``.
"""

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Re-use helpers from the local conftest
from .conftest import make_eval_result

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SYMBOL = "BTC-USDT"
PRICE = 50_000.0
BALANCE = 10_000.0
KELLY = 0.1  # legacy default (no longer the sizing driver - see below)

# ---------------------------------------------------------------------------
# Sizing model (current production, post container/disk merge)
# ---------------------------------------------------------------------------
# _open_position no longer sizes from the agent's per-session balance. It sizes
# from the shared singleton PortfolioManager:
#
#   kelly_fraction  = clamp(traits["risk_tolerance"] default 0.25, 0.1, 1.0)
#   vol_scale       = 1.0 when no atr_*_pct in candle_data
#   bp_mult         = _BP_MULT_NEUTRAL (0.65) when no bear z-scores present
#   adjusted_kelly  = min(1.0, kelly_fraction * vol_scale * bp_mult)
#   requested_usd   = portfolio.max_allocation() * adjusted_kelly
#   size_usd        = portfolio.allocate(...)            # == requested when un-drained
#   fill_price      = price * (1 +/- per_side_slippage_pct(symbol))
#   size            = size_usd / fill_price
#
# sample_agent_record has NO risk_tolerance trait, so kelly_fraction defaults to
# 0.25; candle_data {} gives vol_scale 1.0 and bp_mult 0.65.
RISK_TOLERANCE_DEFAULT = 0.25
BP_MULT_NEUTRAL = 0.65
PORTFOLIO_BALANCE = 100_000.0  # PortfolioManager.DEFAULT_BALANCE
# BTC-USDT is tier1: slippage 1 bps + spread 2 bps = 3 bps per side.
BTC_PER_SIDE_SLIPPAGE_PCT = 3.0 / 10_000  # 0.0003
# Fee-only round-trip used by _close_position (taker 0.075% * 2 sides).
ROUND_TRIP_FEE_PCT = 0.00075 * 2  # 0.0015


def _reset_portfolio():
    """Reset the shared singleton portfolio to a clean $100k state.

    _open_position draws from a module-level singleton PortfolioManager whose
    cash is consumed by every prior open. Unit tests that assert on the exact
    allocation must start from a known balance, so they reset it first.
    """
    from Fast_Swarm.Trading.Services.portfolio_manager import get_portfolio_manager

    pm = get_portfolio_manager()
    pm.update_roster_size(1)
    pm.reset()
    return pm


def _expected_open_sizing(price, side, *, risk_tolerance=RISK_TOLERANCE_DEFAULT):
    """Replicate _open_position's sizing math for a freshly reset portfolio."""
    kelly_fraction = max(0.1, min(1.0, risk_tolerance))
    adjusted_kelly = min(1.0, kelly_fraction * 1.0 * BP_MULT_NEUTRAL)
    size_usd = PORTFOLIO_BALANCE * adjusted_kelly  # max_allocation() == equity/1
    if side == "long":
        fill_price = price * (1 + BTC_PER_SIDE_SLIPPAGE_PCT)
    else:
        fill_price = price * (1 - BTC_PER_SIDE_SLIPPAGE_PCT)
    size = size_usd / fill_price
    return {"size_usd": size_usd, "fill_price": fill_price, "size": size}


def _setup_active_agent(service, agent, balance=BALANCE):
    """Register an agent as actively paper-trading inside the service."""
    service.active_positions[agent.agent_id] = {
        "agent_id": agent.agent_id,
        "agent_name": agent.name,
        "balance": balance,
        "symbols": [SYMBOL],
        "positions": {},
        "started_at": datetime.now(UTC),
        "trades_count": 0,
        "total_pnl": 0.0,
    }


def _setup_open_position(service, agent, side="long", entry_price=PRICE, size=None):
    """Inject an open position into the service's tracking dict."""
    if agent.agent_id not in service.active_positions:
        _setup_active_agent(service, agent)

    pos_size = size or (BALANCE * KELLY / entry_price)
    trade_id = str(uuid.uuid4())
    service.active_positions[agent.agent_id]["positions"][SYMBOL] = {
        "trade_id": trade_id,
        "side": side,
        "entry_price": entry_price,
        "size": pos_size,
        "size_usd": BALANCE * KELLY,
        "entry_time": datetime.now(UTC),
    }
    return trade_id


def _mock_session_with_agent(mock_session, agent):
    """Configure mock_session.exec to return the given agent on first()."""
    result_proxy = MagicMock()
    result_proxy.first.return_value = agent
    mock_session.exec = AsyncMock(return_value=result_proxy)


# ============================================================================
# 1. TestEvaluatePatterns (~10 tests)
# ============================================================================


class TestEvaluatePatterns:
    """Tests for AgentPaperTradingService._evaluate_patterns."""

    @pytest.mark.asyncio
    async def test_no_patterns_returns_hold(self, paper_trading_service, make_agent):
        """Agent with no assigned patterns produces 'hold'."""
        agent = make_agent(assigned_patterns={})
        signal = await paper_trading_service._evaluate_patterns(agent, {})
        assert signal == "hold"

    @pytest.mark.asyncio
    async def test_buy_signal_above_threshold(self, paper_trading_service, make_agent):
        """Strong long-direction entry match produces 'buy'."""
        agent = make_agent(
            assigned_patterns={
                "p1": {
                    "entry_conditions": {"ind": "rsi", "op": "<", "val": 30},
                    "exit_conditions": {},
                    "direction": "long",
                },
            },
            pattern_weights={"p1": 1.0},
        )

        mock_result = make_eval_result(matched=True, confidence=1.0)

        with patch(
            "Fast_Swarm.Trading.Services.agent_paper_trading_service.evaluate_conditions",
            return_value=mock_result,
            create=True,
        ):
            # Patch the import inside _evaluate_patterns
            with patch.dict(
                "sys.modules",
                {
                    "Fast_Swarm.local_agents.backtest.pattern_matcher": MagicMock(
                        evaluate_conditions=MagicMock(return_value=mock_result)
                    )
                },
            ):
                signal = await paper_trading_service._evaluate_patterns(agent, {"rsi": 20})

        assert signal == "buy"

    @pytest.mark.asyncio
    async def test_sell_signal_above_threshold(self, paper_trading_service, make_agent):
        """Strong short-direction entry match produces 'sell'."""
        agent = make_agent(
            assigned_patterns={
                "p1": {
                    "entry_conditions": {"ind": "rsi", "op": ">", "val": 80},
                    "exit_conditions": {},
                    "direction": "short",
                },
            },
            pattern_weights={"p1": 1.0},
        )

        mock_result = make_eval_result(matched=True, confidence=1.0)
        mock_module = MagicMock(evaluate_conditions=MagicMock(return_value=mock_result))

        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": mock_module}):
            signal = await paper_trading_service._evaluate_patterns(agent, {"rsi": 85})

        assert signal == "sell"

    @pytest.mark.asyncio
    async def test_close_wins_over_entry(self, paper_trading_service, make_agent):
        """Exit condition match (close_votes > 0.5) takes priority over entry signals.

        2026-04-08: production now passes ``match_threshold=_PAPER_MATCH_THRESHOLD``
        as a kwarg to evaluate_conditions. The previous side_effect signature
        ``(conditions, data)`` rejected the extra kwarg with a TypeError that
        the production try/except swallowed silently, leaving all votes at 0.
        Side_effect now accepts **kwargs.
        """
        agent = make_agent(
            assigned_patterns={
                "p1": {
                    "entry_conditions": {"ind": "rsi", "op": "<", "val": 30},
                    "exit_conditions": {"ind": "rsi", "op": ">", "val": 70},
                    "direction": "long",
                },
            },
            pattern_weights={"p1": 1.0},
        )

        # Both entry AND exit match
        entry_result = make_eval_result(matched=True, confidence=1.0)
        exit_result = make_eval_result(matched=True, confidence=1.0)

        call_count = 0

        def side_effect(conditions, data, **kwargs):
            nonlocal call_count
            call_count += 1
            # First call is entry, second is exit
            if call_count % 2 == 1:
                return entry_result
            return exit_result

        mock_module = MagicMock(evaluate_conditions=MagicMock(side_effect=side_effect))

        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": mock_module}):
            signal = await paper_trading_service._evaluate_patterns(agent, {})

        assert signal == "close"

    @pytest.mark.asyncio
    async def test_weighted_voting(self, paper_trading_service, make_agent):
        """Patterns weighted by fitness — heavier weight wins the vote."""
        agent = make_agent(
            assigned_patterns={
                "p_long": {
                    "entry_conditions": {"ind": "x"},
                    "exit_conditions": {},
                    "direction": "long",
                },
                "p_short": {
                    "entry_conditions": {"ind": "y"},
                    "exit_conditions": {},
                    "direction": "short",
                },
            },
            # Long pattern has 3x weight
            pattern_weights={"p_long": 3.0, "p_short": 1.0},
        )

        mock_result = make_eval_result(matched=True, confidence=1.0)
        mock_module = MagicMock(evaluate_conditions=MagicMock(return_value=mock_result))

        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": mock_module}):
            signal = await paper_trading_service._evaluate_patterns(agent, {})

        # buy_votes=3.0, sell_votes=1.0 → 3 > 1.5*1 and 3 >= 0.5 → "buy"
        assert signal == "buy"

    @pytest.mark.asyncio
    async def test_import_error_fallback_hold(self, paper_trading_service, make_agent):
        """If pattern_matcher module cannot be imported, fall back to 'hold'."""
        agent = make_agent(
            assigned_patterns={
                "p1": {
                    "entry_conditions": {"ind": "rsi"},
                    "exit_conditions": {},
                    "direction": "long",
                },
            },
        )

        # Remove the module so the import inside _evaluate_patterns fails
        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": None}):
            signal = await paper_trading_service._evaluate_patterns(agent, {})

        assert signal == "hold"

    @pytest.mark.asyncio
    async def test_tie_returns_hold(self, paper_trading_service, make_agent):
        """Equal buy and sell scores (no 1.5x dominance) produce 'hold'."""
        agent = make_agent(
            assigned_patterns={
                "p_long": {
                    "entry_conditions": {"ind": "x"},
                    "exit_conditions": {},
                    "direction": "long",
                },
                "p_short": {
                    "entry_conditions": {"ind": "y"},
                    "exit_conditions": {},
                    "direction": "short",
                },
            },
            pattern_weights={"p_long": 1.0, "p_short": 1.0},
        )

        mock_result = make_eval_result(matched=True, confidence=1.0)
        mock_module = MagicMock(evaluate_conditions=MagicMock(return_value=mock_result))

        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": mock_module}):
            signal = await paper_trading_service._evaluate_patterns(agent, {})

        # buy_votes=1.0, sell_votes=1.0 → neither > 1.5*other → "hold"
        assert signal == "hold"

    @pytest.mark.asyncio
    async def test_single_pattern_buy(self, paper_trading_service, make_agent):
        """Single long pattern that matches entry → 'buy'."""
        agent = make_agent(
            assigned_patterns={
                "only": {
                    "entry_conditions": {"ind": "rsi"},
                    "exit_conditions": {},
                    "direction": "long",
                },
            },
            pattern_weights={"only": 1.0},
        )

        mock_result = make_eval_result(matched=True, confidence=0.8)
        mock_module = MagicMock(evaluate_conditions=MagicMock(return_value=mock_result))

        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": mock_module}):
            signal = await paper_trading_service._evaluate_patterns(agent, {})

        # buy_votes=0.8, sell_votes=0 → 0.8 > 0*1.5 and 0.8 >= 0.5 → "buy"
        assert signal == "buy"

    @pytest.mark.asyncio
    async def test_single_pattern_sell(self, paper_trading_service, make_agent):
        """Single short pattern that matches entry → 'sell'."""
        agent = make_agent(
            assigned_patterns={
                "only": {
                    "entry_conditions": {"ind": "rsi"},
                    "exit_conditions": {},
                    "direction": "short",
                },
            },
            pattern_weights={"only": 1.0},
        )

        mock_result = make_eval_result(matched=True, confidence=0.9)
        mock_module = MagicMock(evaluate_conditions=MagicMock(return_value=mock_result))

        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": mock_module}):
            signal = await paper_trading_service._evaluate_patterns(agent, {})

        # sell_votes=0.9 > 0*1.5 and 0.9 >= 0.5 → "sell"
        assert signal == "sell"

    @pytest.mark.asyncio
    async def test_below_threshold_returns_hold(self, paper_trading_service, make_agent):
        """Entry match with confidence below 0.5 threshold → 'hold'."""
        agent = make_agent(
            assigned_patterns={
                "p1": {
                    "entry_conditions": {"ind": "rsi"},
                    "exit_conditions": {},
                    "direction": "long",
                },
            },
            pattern_weights={"p1": 1.0},
        )

        # confidence 0.3 → buy_votes = 0.3 < 0.5 threshold
        mock_result = make_eval_result(matched=True, confidence=0.3)
        mock_module = MagicMock(evaluate_conditions=MagicMock(return_value=mock_result))

        with patch.dict("sys.modules", {"Fast_Swarm.local_agents.backtest.pattern_matcher": mock_module}):
            signal = await paper_trading_service._evaluate_patterns(agent, {})

        assert signal == "hold"


# ============================================================================
# 2. TestOpenPosition (~8 tests)
# ============================================================================


class TestOpenPosition:
    """Tests for AgentPaperTradingService._open_position."""

    @pytest.mark.asyncio
    async def test_kelly_sizing(self, paper_trading_service, mock_session, sample_agent_record):
        """Position size = portfolio per-agent budget * adjusted_kelly / fill_price.

        Post container/disk merge the size no longer comes from the agent's own
        balance; it is allocated from the shared PortfolioManager. With a fresh
        $100k pool, roster_size 1, default risk_tolerance 0.25, NEUTRAL bear
        multiplier 0.65 and no vol scaling: size_usd = 100000 * (0.25*0.65)
        = 16250. The fill is slippage-adjusted (BTC tier1, +3 bps for a long).
        """
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        result = await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")

        expected = _expected_open_sizing(PRICE, "long")
        assert expected["size_usd"] == pytest.approx(16_250.0)  # pin the derived constant
        assert result["size_usd"] == pytest.approx(expected["size_usd"])
        assert result["size"] == pytest.approx(expected["size"])
        assert result["price"] == pytest.approx(expected["fill_price"])
        assert result["mid_price"] == pytest.approx(PRICE)

    @pytest.mark.asyncio
    @pytest.mark.requires_db
    async def test_trade_recorded_to_db(self, paper_trading_service, mock_session, sample_agent_record):
        """A LiveTradeUnified record is added to the session with source='paper'.

        2026-04-08: production now calls session.add TWICE during _open_position
        — once for the LiveTradeUnified trade row and once for the
        PaperTradingSession state row (so the persisted session reflects the
        new position immediately). The previous assertion on
        ``assert_called_once`` predates that second add.
        """
        from Fast_Swarm.Infrastructure.Models.exchange_models import LiveTradeUnified

        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)

        await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")

        # Find the LiveTradeUnified add call (production also adds a
        # PaperTradingSession row alongside it).
        added = [c.args[0] for c in mock_session.add.call_args_list]
        trade_objs = [obj for obj in added if isinstance(obj, LiveTradeUnified)]
        assert len(trade_objs) == 1, f"expected exactly one LiveTradeUnified add, got {len(trade_objs)}"
        trade_obj = trade_objs[0]
        assert trade_obj.source == "paper"
        assert trade_obj.symbol == SYMBOL
        assert trade_obj.status == "open"
        # Production also commits the PaperTradingSession update, so the
        # commit count is >=1 not exactly 1.
        assert mock_session.commit.await_count >= 1

    @pytest.mark.asyncio
    async def test_position_tracked_in_memory(self, paper_trading_service, mock_session, sample_agent_record):
        """After opening, the position appears in active_positions dict."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        result = await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")

        positions = paper_trading_service.active_positions[agent.agent_id]["positions"]
        assert SYMBOL in positions
        assert positions[SYMBOL]["trade_id"] == result["trade_id"]

    @pytest.mark.asyncio
    async def test_long_position_fields(self, paper_trading_service, mock_session, sample_agent_record):
        """Long position has correct side, fill/mid price, and action.

        Production now returns the slippage-adjusted FILL price in ``price`` and
        the raw mid in ``mid_price``. For a BTC long the fill is +3 bps.
        """
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        result = await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")

        assert result["action"] == "open"
        assert result["side"] == "long"
        assert result["price"] == pytest.approx(PRICE * (1 + BTC_PER_SIDE_SLIPPAGE_PCT))
        assert result["mid_price"] == pytest.approx(PRICE)
        assert result["symbol"] == SYMBOL

    @pytest.mark.asyncio
    async def test_short_position_fields(self, paper_trading_service, mock_session, sample_agent_record):
        """Short position recorded with side='short'."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        result = await paper_trading_service._open_position(mock_session, agent, SYMBOL, "short", PRICE, {}, "bear")

        assert result["side"] == "short"
        assert result["action"] == "open"

        pos = paper_trading_service.active_positions[agent.agent_id]["positions"][SYMBOL]
        assert pos["side"] == "short"

    @pytest.mark.asyncio
    async def test_agent_balance_does_not_drive_sizing(
        self, paper_trading_service, mock_session, sample_agent_record
    ):
        """Sizing comes from the shared portfolio, NOT the agent's session balance.

        The old test asserted size==0 when the per-agent balance was 0, back when
        sizing was balance*kelly. Production now allocates from the shared
        PortfolioManager and ignores the per-session balance entirely, so a
        zero-balance agent still opens a full $16,250 position against a fresh
        pool. This pins that decoupling.
        """
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent, balance=0.0)
        _reset_portfolio()

        result = await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")

        expected = _expected_open_sizing(PRICE, "long")
        assert result["size_usd"] == pytest.approx(expected["size_usd"])
        assert result["size_usd"] == pytest.approx(16_250.0)
        assert result["size"] == pytest.approx(expected["size"])

    @pytest.mark.asyncio
    async def test_drained_portfolio_skips(self, paper_trading_service, mock_session, sample_agent_record):
        """When the shared portfolio cap leaves <$1 of headroom, the open is skipped."""
        from Fast_Swarm.Trading.Services.portfolio_manager import get_portfolio_manager

        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        pm = _reset_portfolio()
        # Drain nearly all cash so allocate() returns < $1.
        await pm.allocate("other-agent", PORTFOLIO_BALANCE - 0.5)

        result = await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")

        assert result["status"] == "skipped"
        assert result["reason"] == "portfolio_cap"
        # Reset so we don't leak the drained state into later tests.
        get_portfolio_manager().reset()

    @pytest.mark.asyncio
    async def test_already_has_position(self, paper_trading_service, mock_session, sample_agent_record):
        """Opening a second position on the same symbol overwrites the first (no guard in service)."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")
        second = await paper_trading_service._open_position(
            mock_session, agent, SYMBOL, "short", PRICE + 1000, {}, "bear"
        )

        # Second call overwrites — the position now reflects the second trade
        pos = paper_trading_service.active_positions[agent.agent_id]["positions"][SYMBOL]
        assert pos["trade_id"] == second["trade_id"]
        assert pos["side"] == "short"

    @pytest.mark.asyncio
    async def test_trades_count_incremented(self, paper_trading_service, mock_session, sample_agent_record):
        """trades_count in active_positions increments on each open."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        assert paper_trading_service.active_positions[agent.agent_id]["trades_count"] == 0
        await paper_trading_service._open_position(mock_session, agent, SYMBOL, "long", PRICE, {}, "bull")
        assert paper_trading_service.active_positions[agent.agent_id]["trades_count"] == 1


# ============================================================================
# 3. TestClosePosition (~8 tests)
# ============================================================================


class TestClosePosition:
    """Tests for AgentPaperTradingService._close_position."""

    @pytest.mark.asyncio
    async def test_long_pnl_calculation(self, paper_trading_service, mock_session, sample_agent_record):
        """Long P&L = (exit_fill - entry) / entry - fee, expressed in percent.

        Post container/disk merge, _close_position applies the canonical
        CRYPTO_COM cost model: the exit fill is slippage-adjusted DOWN by the
        per-side slippage+spread (BTC tier1 = 3 bps), and a fee-only round-trip
        (taker 0.075% * 2 = 0.15%) is subtracted from the decimal PnL. Slippage
        is baked into the fill price, not subtracted as a flat percentage.
        """
        agent = sample_agent_record
        entry = 50_000.0
        exit_price = 51_000.0
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=entry)

        # Mock the trade lookup for updating the DB record
        trade_record = MagicMock()
        result_proxy = MagicMock()
        result_proxy.first.return_value = trade_record
        mock_session.exec = AsyncMock(return_value=result_proxy)

        result = await paper_trading_service._close_position(mock_session, agent, SYMBOL, exit_price, {}, "bull")

        exit_fill = exit_price * (1 - BTC_PER_SIDE_SLIPPAGE_PCT)
        expected_pct = ((exit_fill - entry) / entry - ROUND_TRIP_FEE_PCT) * 100
        assert result["pnl_pct"] == pytest.approx(expected_pct)

    @pytest.mark.asyncio
    async def test_short_pnl_calculation(self, paper_trading_service, mock_session, sample_agent_record):
        """Short P&L = (entry - exit_fill) / entry - fee, expressed in percent.

        Same cost model as the long case, but a short's exit fill is slippage-
        adjusted UP (you buy back at the worse price): exit_fill = price*(1+slip).
        """
        agent = sample_agent_record
        entry = 50_000.0
        exit_price = 49_000.0
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="short", entry_price=entry)

        trade_record = MagicMock()
        result_proxy = MagicMock()
        result_proxy.first.return_value = trade_record
        mock_session.exec = AsyncMock(return_value=result_proxy)

        result = await paper_trading_service._close_position(mock_session, agent, SYMBOL, exit_price, {}, "bear")

        exit_fill = exit_price * (1 + BTC_PER_SIDE_SLIPPAGE_PCT)
        expected_pct = ((entry - exit_fill) / entry - ROUND_TRIP_FEE_PCT) * 100
        assert result["pnl_pct"] == pytest.approx(expected_pct)

    @pytest.mark.asyncio
    async def test_no_position_error(self, paper_trading_service, mock_session, sample_agent_record):
        """Closing a symbol with no open position returns an error dict."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        # No position opened

        result = await paper_trading_service._close_position(mock_session, agent, SYMBOL, PRICE, {}, "bull")

        assert "error" in result
        assert "No position" in result["error"]

    @pytest.mark.asyncio
    async def test_balance_update(self, paper_trading_service, mock_session, sample_agent_record):
        """Balance increases by pnl_usd on profitable close."""
        agent = sample_agent_record
        entry = 50_000.0
        exit_price = 52_000.0
        _setup_active_agent(paper_trading_service, agent, balance=BALANCE)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=entry)

        trade_record = MagicMock()
        result_proxy = MagicMock()
        result_proxy.first.return_value = trade_record
        mock_session.exec = AsyncMock(return_value=result_proxy)

        result = await paper_trading_service._close_position(mock_session, agent, SYMBOL, exit_price, {}, "bull")

        new_balance = paper_trading_service.active_positions[agent.agent_id]["balance"]
        assert new_balance == pytest.approx(BALANCE + result["pnl_usd"])

    @pytest.mark.asyncio
    @pytest.mark.requires_db
    async def test_trade_record_updated(self, paper_trading_service, mock_session, sample_agent_record):
        """The DB trade record gets exit_time, exit_price, pnl, status='closed'."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=PRICE)

        trade_record = MagicMock()
        result_proxy = MagicMock()
        result_proxy.first.return_value = trade_record
        mock_session.exec = AsyncMock(return_value=result_proxy)

        await paper_trading_service._close_position(mock_session, agent, SYMBOL, PRICE + 500, {}, "bull")

        # exit_price stored is the slippage-adjusted FILL (long sells -3 bps),
        # not the raw mid. The mid is preserved in requested_price.
        exit_fill = (PRICE + 500) * (1 - BTC_PER_SIDE_SLIPPAGE_PCT)
        assert trade_record.status == "closed"
        assert trade_record.exit_price == Decimal(str(exit_fill))
        assert trade_record.requested_price == Decimal(str(PRICE + 500))
        # _close_position is called with reason="bull" here, so exit_reason="bull".
        assert trade_record.exit_reason == "bull"
        assert trade_record.exit_time is not None

    @pytest.mark.asyncio
    async def test_position_removed(self, paper_trading_service, mock_session, sample_agent_record):
        """After closing, the symbol is removed from active_positions."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=PRICE)

        trade_record = MagicMock()
        result_proxy = MagicMock()
        result_proxy.first.return_value = trade_record
        mock_session.exec = AsyncMock(return_value=result_proxy)

        await paper_trading_service._close_position(mock_session, agent, SYMBOL, PRICE + 100, {}, "bull")

        positions = paper_trading_service.active_positions[agent.agent_id]["positions"]
        assert SYMBOL not in positions

    @pytest.mark.asyncio
    async def test_duration_seconds(self, paper_trading_service, mock_session, sample_agent_record):
        """duration_seconds is a positive number (exit_time - entry_time)."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=PRICE)

        trade_record = MagicMock()
        result_proxy = MagicMock()
        result_proxy.first.return_value = trade_record
        mock_session.exec = AsyncMock(return_value=result_proxy)

        result = await paper_trading_service._close_position(mock_session, agent, SYMBOL, PRICE, {}, "bull")

        assert "duration_seconds" in result
        assert result["duration_seconds"] >= 0

    @pytest.mark.asyncio
    @pytest.mark.requires_db
    async def test_realized_pnl_recorded(self, paper_trading_service, mock_session, sample_agent_record):
        """realized_pnl field is set on the trade record."""
        agent = sample_agent_record
        entry = 50_000.0
        exit_price = 51_000.0
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=entry)

        trade_record = MagicMock()
        result_proxy = MagicMock()
        result_proxy.first.return_value = trade_record
        mock_session.exec = AsyncMock(return_value=result_proxy)

        result = await paper_trading_service._close_position(mock_session, agent, SYMBOL, exit_price, {}, "bull")

        # realized_pnl should be set to the Decimal pnl value
        assert trade_record.realized_pnl is not None
        assert float(trade_record.realized_pnl) == pytest.approx(result["pnl_usd"], abs=0.01)


# ============================================================================
# 4. TestEvaluateAndTrade (~5 tests)
# ============================================================================


class TestEvaluateAndTrade:
    """Tests for AgentPaperTradingService.evaluate_and_trade."""

    @pytest.mark.asyncio
    async def test_defensive_trigger_force_closes(self, paper_trading_service, mock_session, sample_agent_record):
        """defensive_trigger=1 with an open position forces a close.

        2026-04-08: production now does THREE exec calls in evaluate_and_trade:
        1. Agent lookup
        2. PaperTradingSession lookup (for circuit-breaker initial_balance)
        3. Trade lookup in _close_position
        The test was only setting up two. Added a real PaperTradingSession
        mock with a numeric initial_balance so _check_circuit_breaker can do
        a float comparison.
        """
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=PRICE)

        _mock_session_with_agent(mock_session, agent)

        trade_record = MagicMock()
        session_record = MagicMock(initial_balance=10000.0)

        call_count = 0

        async def exec_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            proxy = MagicMock()
            if call_count == 1:
                # Agent lookup
                proxy.first.return_value = agent
            elif call_count == 2:
                # PaperTradingSession lookup for circuit-breaker
                proxy.first.return_value = session_record
            else:
                # Trade lookup in _close_position
                proxy.first.return_value = trade_record
            return proxy

        mock_session.exec = AsyncMock(side_effect=exec_side_effect)

        candle = {"defensive_trigger": 1}
        result = await paper_trading_service.evaluate_and_trade(
            mock_session, agent.agent_id, SYMBOL, PRICE + 100, candle
        )

        assert result is not None
        assert result["action"] == "close"

    @pytest.mark.asyncio
    async def test_defensive_trigger_blocks_opening(self, paper_trading_service, mock_session, sample_agent_record):
        """defensive_trigger=1 without open position blocks new trades (returns None)."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        # No position open

        _mock_session_with_agent(mock_session, agent)

        candle = {"defensive_trigger": 1}
        result = await paper_trading_service.evaluate_and_trade(mock_session, agent.agent_id, SYMBOL, PRICE, candle)

        assert result is None

    @pytest.mark.asyncio
    async def test_buy_path(self, paper_trading_service, mock_session, sample_agent_record):
        """evaluate -> buy signal -> opens long position.

        A new-entry signal must clear the _ai_zone_gate, which requires
        _estimate_confidence(candle_data) >= ai_threshold (0.65) to proceed
        without an LLM call. The empty candle the old test passed scored 0.0
        and was blocked, so the path was never reached. We feed indicators
        that score 0.7 (RSI extreme 0.3 + ADX>25 0.2 + stoch extreme 0.2).
        The shared portfolio is reset so _open_position has cash to allocate.
        """
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        _mock_session_with_agent(mock_session, agent)
        candle = {"rsi_14": 20.0, "adx_14": 30.0, "stoch_k": 10.0}

        with patch.object(paper_trading_service, "_evaluate_patterns", new_callable=AsyncMock, return_value="buy"):
            result = await paper_trading_service.evaluate_and_trade(
                mock_session, agent.agent_id, SYMBOL, PRICE, candle
            )

        assert result is not None
        assert result["action"] == "open"
        assert result["side"] == "long"

    @pytest.mark.asyncio
    async def test_sell_path(self, paper_trading_service, mock_session, sample_agent_record):
        """evaluate -> sell signal -> opens short position.

        Same AI-zone-gate requirement as test_buy_path: feed indicators that
        score >= 0.65 confidence so the short entry is actually reached.
        """
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _reset_portfolio()

        _mock_session_with_agent(mock_session, agent)
        candle = {"rsi_14": 80.0, "adx_14": 30.0, "stoch_k": 90.0}

        with patch.object(paper_trading_service, "_evaluate_patterns", new_callable=AsyncMock, return_value="sell"):
            result = await paper_trading_service.evaluate_and_trade(
                mock_session, agent.agent_id, SYMBOL, PRICE, candle
            )

        assert result is not None
        assert result["action"] == "open"
        assert result["side"] == "short"

    @pytest.mark.asyncio
    async def test_close_path(self, paper_trading_service, mock_session, sample_agent_record):
        """evaluate → close signal with open position → closes position."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)
        _setup_open_position(paper_trading_service, agent, side="long", entry_price=PRICE)

        # 2026-04-08: exec called THREE times in current production:
        # 1. Agent lookup, 2. PaperTradingSession lookup (circuit-breaker
        # initial_balance), 3. Trade lookup in _close_position. Test was
        # only mocking the first two positions and the second got a generic
        # MagicMock whose .initial_balance was unsubscriptable.
        trade_record = MagicMock()
        session_record = MagicMock(initial_balance=10000.0)
        call_count = 0

        async def exec_side_effect(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            proxy = MagicMock()
            if call_count == 1:
                proxy.first.return_value = agent
            elif call_count == 2:
                proxy.first.return_value = session_record
            else:
                proxy.first.return_value = trade_record
            return proxy

        mock_session.exec = AsyncMock(side_effect=exec_side_effect)

        with patch.object(paper_trading_service, "_evaluate_patterns", new_callable=AsyncMock, return_value="close"):
            result = await paper_trading_service.evaluate_and_trade(
                mock_session, agent.agent_id, SYMBOL, PRICE + 200, {}
            )

        assert result is not None
        assert result["action"] == "close"

    @pytest.mark.asyncio
    async def test_hold_path(self, paper_trading_service, mock_session, sample_agent_record):
        """evaluate → hold signal → no action (returns None)."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)

        _mock_session_with_agent(mock_session, agent)

        with patch.object(paper_trading_service, "_evaluate_patterns", new_callable=AsyncMock, return_value="hold"):
            result = await paper_trading_service.evaluate_and_trade(mock_session, agent.agent_id, SYMBOL, PRICE, {})

        assert result is None


# ============================================================================
# 5. TestLifecycle (~4 tests)
# ============================================================================


class TestLifecycle:
    """Tests for start/stop/pause/resume/get_active_agents."""

    @pytest.mark.asyncio
    async def test_start_paper_trading(self, paper_trading_service, mock_session, sample_agent_record):
        """start_paper_trading registers the agent in active_positions.

        Post container/disk merge start_paper_trading runs check_promotion_gate
        (Crucible + PROMO-2) before registering. That gate is exercised by its
        own tests; here we bypass it via bypass_crucible_check=True so the test
        stays focused on the registration side effect it was written to pin.
        """
        agent = sample_agent_record
        _mock_session_with_agent(mock_session, agent)

        result = await paper_trading_service.start_paper_trading(
            mock_session, agent.agent_id, symbols=["BTC-USDT"], initial_balance=5000.0,
            bypass_crucible_check=True,
        )

        assert result["status"] == "started"
        assert agent.agent_id in paper_trading_service.active_positions
        info = paper_trading_service.active_positions[agent.agent_id]
        assert info["balance"] == 5000.0
        assert info["symbols"] == ["BTC-USDT"]

    @pytest.mark.asyncio
    async def test_stop_paper_trading(self, paper_trading_service, mock_session, sample_agent_record):
        """stop_paper_trading removes the agent from active_positions.

        2026-04-08: production stop_paper_trading was changed to require a
        session arg (it persists the cleanup to paper_trading_sessions). The
        test was lagging the rename.
        """
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)

        result = await paper_trading_service.stop_paper_trading(mock_session, agent.agent_id)

        assert result["status"] == "stopped"
        assert agent.agent_id not in paper_trading_service.active_positions
        assert "duration_seconds" in result

    @pytest.mark.asyncio
    async def test_get_active_agents(self, paper_trading_service, make_agent):
        """get_active_agents returns info for all registered agents."""
        a1 = make_agent(agent_id="a1", name="Agent1")
        a2 = make_agent(agent_id="a2", name="Agent2")
        _setup_active_agent(paper_trading_service, a1)
        _setup_active_agent(paper_trading_service, a2)

        agents = await paper_trading_service.get_active_agents()

        assert len(agents) == 2
        agent_ids = {a["agent_id"] for a in agents}
        assert agent_ids == {"a1", "a2"}

    @pytest.mark.asyncio
    async def test_pause_and_resume(self, paper_trading_service, sample_agent_record):
        """Pause sets paused=True, resume sets paused=False."""
        agent = sample_agent_record
        _setup_active_agent(paper_trading_service, agent)

        # Pause
        pause_result = await paper_trading_service.pause_trading(agent.agent_id)
        assert pause_result["status"] == "paused"
        assert paper_trading_service.is_paused(agent.agent_id) is True

        # Resume
        resume_result = await paper_trading_service.resume_trading(agent.agent_id)
        assert resume_result["status"] == "resumed"
        assert paper_trading_service.is_paused(agent.agent_id) is False

    @pytest.mark.asyncio
    async def test_stop_nonexistent_agent(self, paper_trading_service, mock_session):
        """Stopping an agent that isn't trading returns an error.

        2026-04-08: stop_paper_trading now takes (session, agent_id).
        """
        result = await paper_trading_service.stop_paper_trading(mock_session, "nonexistent-id")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_pause_nonexistent_agent(self, paper_trading_service):
        """Pausing an agent that isn't trading returns an error."""
        result = await paper_trading_service.pause_trading("nonexistent-id")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_start_inactive_agent(self, paper_trading_service, mock_session, make_agent):
        """Starting paper trading for a non-active agent returns an error."""
        agent = make_agent(status="retired")
        _mock_session_with_agent(mock_session, agent)

        result = await paper_trading_service.start_paper_trading(mock_session, agent.agent_id)

        assert "error" in result
        assert "not active" in result["error"]
