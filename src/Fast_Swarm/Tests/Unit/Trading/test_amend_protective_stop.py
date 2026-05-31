"""
Unit tests for _amend_protective_stop — Task 2.2

EDD red phase: written before implementation.
Validates: cancel-and-replace flow, atomicity invariant on protection_state,
retry budget, DEGRADED on exhaustion, idempotent client_oid lineage.
All exchange calls mocked.
"""

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_service():
    from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

    return AgentLiveTradingService(api_key="k", api_secret="s", use_sandbox=True)


def _make_position(
    *,
    stop_order_id: str = "stop-orig",
    entry_client_oid: str = "entry-oid",
    revision_count: int = 0,
    protection_state: str = "PROTECTED",
) -> dict:
    return {
        "entry_price": 50000.0,
        "side": "buy",
        "size": 0.01,
        "size_usd": 500.0,
        "peak_price": 50000.0,
        "trailing_stop_price": 49500.0,
        "breakeven_activated": False,
        "revision_count": revision_count,
        "stop_order_id": stop_order_id,
        "trail_pct": 1.0,
        "entry_client_oid": entry_client_oid,
        "protection_state": protection_state,
        "symbol": "BTCUSD-PERP",
    }


class _FakeRest:
    """Stub REST client — methods assigned per-test to avoid bound-method issues."""
    pass


def _make_rest(**methods) -> _FakeRest:
    """Create a stub REST client with the given async methods."""
    r = _FakeRest()
    for name, fn in methods.items():
        setattr(r, name, fn)
    return r


# ---------------------------------------------------------------------------
# Method exists and has the expected signature
# ---------------------------------------------------------------------------


class TestAmendProtectiveStopExists:
    def test_method_exists(self):
        svc = _make_service()
        assert hasattr(svc, "_amend_protective_stop"), (
            "AgentLiveTradingService must have _amend_protective_stop method"
        )

    def test_method_is_coroutine(self):
        import inspect

        svc = _make_service()
        assert inspect.iscoroutinefunction(svc._amend_protective_stop), (
            "_amend_protective_stop must be async"
        )


# ---------------------------------------------------------------------------
# Happy path: cancel old stop, place new stop
# ---------------------------------------------------------------------------


class TestAmendProtectiveStopHappyPath:
    @pytest.mark.asyncio
    async def test_cancels_old_stop_order(self):
        """Must cancel the existing stop_order_id before placing the new one."""
        svc = _make_service()
        pos = _make_position(stop_order_id="stop-old")
        cancelled_ids = []

        async def _fake_cancel(order_id, symbol=None):
            cancelled_ids.append(order_id)
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            return {"order_id": "stop-new", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        await svc._amend_protective_stop(pos, new_trigger_price=49000.0)

        assert "stop-old" in cancelled_ids

    @pytest.mark.asyncio
    async def test_places_new_stop_after_cancel(self):
        """Must place a new stop order after cancelling the old one."""
        svc = _make_service()
        pos = _make_position(stop_order_id="stop-old", entry_client_oid="entry-oid")
        placed_calls = []

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            placed_calls.append(kwargs)
            return {"order_id": "stop-new", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        await svc._amend_protective_stop(pos, new_trigger_price=49000.0)

        assert len(placed_calls) == 1

    @pytest.mark.asyncio
    async def test_updates_stop_order_id(self):
        """Position dict must be updated with the new stop_order_id after success."""
        svc = _make_service()
        pos = _make_position(stop_order_id="stop-old")

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            return {"order_id": "stop-new-999", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        await svc._amend_protective_stop(pos, new_trigger_price=49000.0)

        assert pos["stop_order_id"] == "stop-new-999"

    @pytest.mark.asyncio
    async def test_increments_revision_count(self):
        """revision_count must be incremented after a successful amend."""
        svc = _make_service()
        pos = _make_position(revision_count=2)

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            return {"order_id": "stop-new", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        await svc._amend_protective_stop(pos, new_trigger_price=49000.0)

        assert pos["revision_count"] == 3

    @pytest.mark.asyncio
    async def test_client_oid_contains_revision(self):
        """New stop client_oid must encode revision for idempotency."""
        svc = _make_service()
        pos = _make_position(entry_client_oid="entry-abc", revision_count=1)
        placed_oids = []

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            placed_oids.append(kwargs.get("client_oid", ""))
            return {"order_id": "stop-new", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        await svc._amend_protective_stop(pos, new_trigger_price=49000.0)

        assert len(placed_oids) == 1
        oid = placed_oids[0]
        assert "entry-abc" in oid or "stop" in oid.lower(), (
            "client_oid must encode entry_client_oid or indicate stop revision"
        )
        assert "2" in oid or "rev" in oid.lower(), (
            "client_oid must contain the new revision number"
        )


# ---------------------------------------------------------------------------
# Atomicity invariant: protection_state transitions
# ---------------------------------------------------------------------------


class TestAmendProtectiveStopAtomicity:
    @pytest.mark.asyncio
    async def test_protection_state_pending_during_replace(self):
        """Between cancel ack and place ack, protection_state must be PROTECTED_PENDING_REPLACE."""
        svc = _make_service()
        pos = _make_position()
        states_observed = []

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            states_observed.append(pos.get("protection_state"))
            return {"order_id": "stop-new", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        await svc._amend_protective_stop(pos, new_trigger_price=49000.0)

        assert "PROTECTED_PENDING_REPLACE" in states_observed, (
            "protection_state must be PROTECTED_PENDING_REPLACE while new stop is being placed"
        )

    @pytest.mark.asyncio
    async def test_protection_state_protected_after_success(self):
        """After a successful amend, protection_state must be PROTECTED."""
        svc = _make_service()
        pos = _make_position()

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            return {"order_id": "stop-new", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        await svc._amend_protective_stop(pos, new_trigger_price=49000.0)

        assert pos["protection_state"] == "PROTECTED"


# ---------------------------------------------------------------------------
# Cancel failure: keep old stop
# ---------------------------------------------------------------------------


class TestAmendProtectiveStopCancelFailure:
    @pytest.mark.asyncio
    async def test_cancel_failure_does_not_place_new_stop(self):
        """If cancel fails, no new stop must be placed."""
        svc = _make_service()
        pos = _make_position(stop_order_id="stop-keep")
        place_calls = []

        async def _fake_cancel(order_id, symbol=None):
            raise RuntimeError("cancel rejected")

        async def _fake_place_stop(*args, **kwargs):
            place_calls.append(kwargs)
            return {"order_id": "stop-new", "status": "NEW"}

        svc._rest_client = _make_rest(
            cancel_order=_fake_cancel,
            place_stop_loss_order=_fake_place_stop,
        )

        try:
            await svc._amend_protective_stop(pos, new_trigger_price=49000.0)
        except Exception:
            pass

        assert len(place_calls) == 0, "Must NOT place when cancel fails"

    @pytest.mark.asyncio
    async def test_cancel_failure_preserves_old_stop_order_id(self):
        """If cancel fails, stop_order_id must stay unchanged."""
        svc = _make_service()
        pos = _make_position(stop_order_id="stop-keep")

        async def _fake_cancel(order_id, symbol=None):
            raise RuntimeError("cancel rejected")

        svc._rest_client = _make_rest(cancel_order=_fake_cancel)

        try:
            await svc._amend_protective_stop(pos, new_trigger_price=49000.0)
        except Exception:
            pass

        assert pos["stop_order_id"] == "stop-keep"


# ---------------------------------------------------------------------------
# Replace failure: retry budget and DEGRADED state
# ---------------------------------------------------------------------------


class TestAmendProtectiveStopRetryBudget:
    @pytest.mark.asyncio
    async def test_replace_failure_retries_up_to_3(self):
        """If place_stop_loss_order keeps failing, must retry up to 3 times total."""
        svc = _make_service()
        pos = _make_position()
        place_attempts = []

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            place_attempts.append(1)
            raise RuntimeError("exchange error")

        # Patch asyncio.sleep to avoid actual delay in tests
        import asyncio
        from unittest.mock import patch

        with patch.object(asyncio, "sleep", return_value=None):
            svc._rest_client = _make_rest(
                cancel_order=_fake_cancel,
                place_stop_loss_order=_fake_place_stop,
            )

            try:
                await svc._amend_protective_stop(pos, new_trigger_price=49000.0)
            except Exception:
                pass

        assert 1 <= len(place_attempts) <= 3, (
            f"Expected 1-3 place attempts, got {len(place_attempts)}"
        )

    @pytest.mark.asyncio
    async def test_replace_exhaustion_marks_degraded(self):
        """After all retries fail, protection_state must be DEGRADED."""
        svc = _make_service()
        pos = _make_position()

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place_stop(*args, **kwargs):
            raise RuntimeError("exchange error")

        import asyncio
        from unittest.mock import patch

        with patch.object(asyncio, "sleep", return_value=None):
            svc._rest_client = _make_rest(
                cancel_order=_fake_cancel,
                place_stop_loss_order=_fake_place_stop,
            )

            try:
                await svc._amend_protective_stop(pos, new_trigger_price=49000.0)
            except Exception:
                pass

        assert pos.get("protection_state") == "DEGRADED", (
            "protection_state must be DEGRADED after retry exhaustion"
        )


# ---------------------------------------------------------------------------
# Rate-limit gate: MIN_STOP_AMEND_DELTA_PCT
# ---------------------------------------------------------------------------


class TestAmendProtectiveStopRateLimit:
    @pytest.mark.asyncio
    async def test_skips_amend_when_delta_too_small(self):
        """Must skip the amend if price change is below MIN_STOP_AMEND_DELTA_PCT (0.2%)."""
        svc = _make_service()
        pos = _make_position(stop_order_id="stop-orig")
        # Existing stop is 49500; new trigger only 0.01% different — below 0.2% threshold
        pos["trailing_stop_price"] = 49500.0
        cancel_calls = []

        async def _fake_cancel(order_id, symbol=None):
            cancel_calls.append(order_id)
            return {"status": "CANCELLED"}

        svc._rest_client = _make_rest(cancel_order=_fake_cancel)

        await svc._amend_protective_stop(pos, new_trigger_price=49505.0)  # +0.01%

        assert len(cancel_calls) == 0, (
            "Must NOT amend when delta is below MIN_STOP_AMEND_DELTA_PCT"
        )
