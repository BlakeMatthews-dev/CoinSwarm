"""
Unit tests for CryptoComRESTClient POST_ONLY and order amendment — Tasks 2.3 + 2.4

EDD red phase: written before implementation.
All HTTP calls mocked — no real exchange connection.
"""

from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_client():
    from Fast_Swarm.exchanges.cryptocom_rest import CryptoComRESTClient

    client = CryptoComRESTClient(api_key="k", api_secret="s", use_sandbox=True)
    # Pre-populate instrument meta so quantize_order and _validate_min_order pass
    from decimal import Decimal

    client._instrument_meta["BTCUSD-PERP"] = MagicMock(
        quantity_decimals=4,
        price_decimals=2,
        min_quantity=Decimal("0.0001"),
        min_notional_usd=Decimal("10.0"),
    )
    # Mark metadata as ready so quantize_order does not raise
    client._instrument_meta_ready.set()
    return client


def _make_successful_order_response(client_oid: str) -> dict:
    return {
        "order_id": "ord-123",
        "client_oid": client_oid,
        "status": "NEW",
    }


# ---------------------------------------------------------------------------
# POST_ONLY parameter on place_limit_order
# ---------------------------------------------------------------------------


class TestPlaceLimitOrderPostOnly:
    @pytest.mark.asyncio
    async def test_post_only_adds_exec_inst_to_payload(self):
        """place_limit_order(post_only=True) must include exec_inst=['POST_ONLY'] in params."""
        client = _make_client()
        captured_params = {}

        async def _fake_request(method, params):
            captured_params.update(params)
            return {"order_id": "o1", "client_oid": params["client_oid"], "status": "NEW"}

        client._signed_request_with_retry = _fake_request

        await client.place_limit_order(
            symbol="BTCUSD-PERP",
            side="buy",
            size=0.001,
            price=50000.0,
            client_oid="test-oid-1",
            post_only=True,
        )

        assert "exec_inst" in captured_params, (
            "place_limit_order(post_only=True) must send exec_inst in request params"
        )
        assert "POST_ONLY" in captured_params["exec_inst"], (
            "exec_inst must contain 'POST_ONLY'"
        )

    @pytest.mark.asyncio
    async def test_non_post_only_no_exec_inst(self):
        """place_limit_order(post_only=False) must NOT send exec_inst."""
        client = _make_client()
        captured_params = {}

        async def _fake_request(method, params):
            captured_params.update(params)
            return {"order_id": "o1", "client_oid": params["client_oid"], "status": "NEW"}

        client._signed_request_with_retry = _fake_request

        await client.place_limit_order(
            symbol="BTCUSD-PERP",
            side="buy",
            size=0.001,
            price=50000.0,
            client_oid="test-oid-2",
            post_only=False,
        )

        assert "exec_inst" not in captured_params, (
            "place_limit_order(post_only=False) must NOT include exec_inst"
        )

    @pytest.mark.asyncio
    async def test_default_is_not_post_only(self):
        """Default call without post_only must not include exec_inst."""
        client = _make_client()
        captured_params = {}

        async def _fake_request(method, params):
            captured_params.update(params)
            return {"order_id": "o1", "client_oid": params["client_oid"], "status": "NEW"}

        client._signed_request_with_retry = _fake_request

        await client.place_limit_order(
            symbol="BTCUSD-PERP",
            side="buy",
            size=0.001,
            price=50000.0,
            client_oid="test-oid-3",
        )

        assert "exec_inst" not in captured_params

    @pytest.mark.asyncio
    async def test_post_only_signature_accepted(self):
        """Calling place_limit_order with post_only kwarg must not raise TypeError."""
        client = _make_client()

        async def _fake_request(method, params):
            return {"order_id": "o1", "client_oid": params["client_oid"], "status": "NEW"}

        client._signed_request_with_retry = _fake_request

        # Must not raise
        result = await client.place_limit_order(
            symbol="BTCUSD-PERP",
            side="buy",
            size=0.001,
            price=50000.0,
            client_oid="test-oid-4",
            post_only=True,
        )
        assert "order_id" in result


# ---------------------------------------------------------------------------
# replace_limit_order helper (Task 2.4)
# ---------------------------------------------------------------------------


class TestReplaceLimitOrder:
    @pytest.mark.asyncio
    async def test_replace_cancels_then_places(self):
        """replace_limit_order must: (1) cancel old order, (2) place new limit order."""
        client = _make_client()
        cancel_calls = []
        place_calls = []

        async def _fake_cancel(order_id, symbol=None):
            cancel_calls.append(order_id)
            return {"status": "CANCELLED"}

        async def _fake_place(*args, **kwargs):
            place_calls.append(kwargs)
            return {"order_id": "new-ord", "client_oid": kwargs["client_oid"], "status": "NEW"}

        client.cancel_order = _fake_cancel
        client.place_limit_order = _fake_place

        await client.replace_limit_order(
            order_id="old-ord",
            symbol="BTCUSD-PERP",
            new_price=50100.0,
            new_size=0.001,
            client_oid_root="root-oid",
            revision=1,
        )

        assert len(cancel_calls) == 1, "replace must cancel once"
        assert cancel_calls[0] == "old-ord"
        assert len(place_calls) == 1, "replace must place one new order"

    @pytest.mark.asyncio
    async def test_replace_client_oid_lineage(self):
        """replace_limit_order must generate client_oid with revision suffix."""
        client = _make_client()
        placed_oid = None

        async def _fake_cancel(order_id, symbol=None):
            return {"status": "CANCELLED"}

        async def _fake_place(*args, **kwargs):
            nonlocal placed_oid
            placed_oid = kwargs["client_oid"]
            return {"order_id": "new-ord", "client_oid": placed_oid, "status": "NEW"}

        client.cancel_order = _fake_cancel
        client.place_limit_order = _fake_place

        await client.replace_limit_order(
            order_id="old-ord",
            symbol="BTCUSD-PERP",
            new_price=50100.0,
            new_size=0.001,
            client_oid_root="root-oid",
            revision=2,
        )

        assert placed_oid is not None
        assert "root-oid" in placed_oid, "client_oid must contain the root"
        assert "2" in placed_oid or "rev" in placed_oid.lower(), (
            "client_oid must contain the revision number"
        )

    @pytest.mark.asyncio
    async def test_cancel_failure_propagates(self):
        """If cancel fails, replace must not place a new order."""
        client = _make_client()
        place_calls = []

        async def _fake_cancel(order_id, symbol=None):
            raise RuntimeError("cancel failed")

        async def _fake_place(*args, **kwargs):
            place_calls.append(kwargs)
            return {}

        client.cancel_order = _fake_cancel
        client.place_limit_order = _fake_place

        with pytest.raises((RuntimeError, Exception)):
            await client.replace_limit_order(
                order_id="old-ord",
                symbol="BTCUSD-PERP",
                new_price=50100.0,
                new_size=0.001,
                client_oid_root="root-oid",
                revision=1,
            )

        assert len(place_calls) == 0, "Must NOT place after cancel failure"
