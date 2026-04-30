"""
Sandbox integration test for EXEC-8 — exchange-side stop-loss orders.

Verifies the prerequisite that survives process death: every entry-filled
position has a stop-loss order *resting on the exchange*. The full
acceptance procedure (kill the process, watch the stop fire, observe
position closes via the exchange UI) is operator-driven and runs the
same flow this test exercises programmatically.

Procedure for the manual operator phase (do this once before each Week C
ramp):

    1. Run this test with sandbox creds set:

        export CRYPTOCOM_API_KEY=<sandbox-key>
        export CRYPTOCOM_API_SECRET=<sandbox-secret>
        pytest src/Fast_Swarm/Tests/Integration/Trading/test_stop_loss_exchange_side.py::test_stop_is_resting_on_exchange_after_entry_fill -s

    2. Note the stop_order_id printed by the test.
    3. Kill any running app processes.
    4. Open the Crypto.com sandbox UI; verify the stop is still listed.
    5. Manually move the trigger price to current market or wait for organic
       trigger; verify the position closes WITHOUT any Python process running.
    6. The sandbox account should show: entry filled, stop fired, position 0.

This test only covers steps 1-2 programmatically; 3-6 are unavoidably
manual because pytest cannot kill itself and continue observing.
"""

import asyncio
import os
import uuid

import pytest

from Fast_Swarm.exchanges.cryptocom_rest import (
    CryptoComRESTClient,
    OrderRejectedError,
)

# Sandbox account is on testnet; minimum viable amount must be greater than
# every symbol's min_notional. $20 is comfortably above the $10 default and
# any tested symbol's per-symbol minimum.
TEST_NOTIONAL_USD = 20.0
TEST_SYMBOL = os.environ.get("STOP_TEST_SYMBOL", "BTCUSD-PERP")
STOP_LOSS_PCT_FOR_TEST = 0.05


@pytest.fixture
async def sandbox_client():
    """Initialized client against the Crypto.com sandbox."""
    client = CryptoComRESTClient(
        api_key=os.environ["CRYPTOCOM_API_KEY"],
        api_secret=os.environ["CRYPTOCOM_API_SECRET"],
        use_sandbox=True,
        timeout=15.0,
    )
    await client.load_instrument_meta()
    yield client
    await client.close()


@pytest.mark.requires_sandbox
@pytest.mark.integration
@pytest.mark.asyncio
async def test_stop_is_resting_on_exchange_after_entry_fill(sandbox_client):
    """
    Entry → fill → stop placed → stop visible via get_open_orders().

    This is the property that "process death does not equal naked exposure"
    rests on: the stop is on the exchange, not in our process. Even if this
    test process is killed right after assertion, the stop remains active
    and would fire on its own.
    """
    # Use a tiny size sized from the symbol's min_quantity * 1.1 so we don't
    # waste sandbox margin and we don't get rejected for being too small.
    meta = sandbox_client._instrument_meta.get(TEST_SYMBOL)
    assert meta is not None, f"Symbol {TEST_SYMBOL} not in instrument cache"

    # Read current price for trigger calculation. Sandbox tickers can be stale,
    # so we accept either a fresh ticker or fall back to a known-recent value.
    ticker = await sandbox_client.get_ticker(TEST_SYMBOL)
    last_price = float(ticker.get("last_price") or ticker.get("a") or 50000.0)

    size = TEST_NOTIONAL_USD / last_price
    # Quantize to per-symbol precision so place_market_order doesn't reject.
    quantized_size, _ = sandbox_client.quantize_order(TEST_SYMBOL, size, last_price)
    if quantized_size < meta.min_quantity:
        pytest.skip(
            f"$20 notional sizes below min_quantity={meta.min_quantity} for {TEST_SYMBOL}; "
            f"increase TEST_NOTIONAL_USD or pick a different STOP_TEST_SYMBOL."
        )

    entry_oid = f"sandbox-entry-{uuid.uuid4().hex[:12]}"
    stop_oid = f"{entry_oid}-stop"

    # 1. Open a long position via market order.
    entry = await sandbox_client.place_market_order(
        symbol=TEST_SYMBOL,
        side="buy",
        size=float(quantized_size),
        client_oid=entry_oid,
        reference_price=last_price,
    )
    assert entry.get("order_id"), f"Entry placement failed: {entry}"

    # 2. Wait briefly for fill, then place protective stop.
    # Sandbox fills are typically near-instant for market orders.
    await asyncio.sleep(2.0)

    trigger = last_price * (1 - STOP_LOSS_PCT_FOR_TEST)

    try:
        stop = await sandbox_client.place_stop_loss_order(
            symbol=TEST_SYMBOL,
            side="sell",
            size=float(quantized_size),
            trigger_price=trigger,
            client_oid=stop_oid,
        )
    except OrderRejectedError as e:
        # Trigger already breached (sandbox prices can move fast) — close out.
        await sandbox_client.close_position(TEST_SYMBOL)
        pytest.skip(f"Stop trigger already breached at placement: {e}")

    assert stop.get("order_id"), f"Stop placement failed: {stop}"
    print(f"\n[EXEC-8 sandbox] entry order_id: {entry['order_id']}")
    print(f"[EXEC-8 sandbox] stop  order_id: {stop['order_id']}")
    print(f"[EXEC-8 sandbox] trigger price:  {trigger}")
    print("[EXEC-8 sandbox] You may now kill this process and verify the")
    print("                  stop remains active in the Crypto.com sandbox UI.")

    # 3. Confirm the stop appears in get_open_orders() — proves it's resting
    # on the exchange, independent of our in-memory state.
    open_orders = await sandbox_client.get_open_orders(TEST_SYMBOL)
    stop_oids_resting = {o.get("client_oid") for o in (open_orders or [])}
    assert stop_oid in stop_oids_resting, (
        f"Stop {stop_oid!r} not visible in get_open_orders; got: {stop_oids_resting}"
    )

    # Cleanup: cancel the resting stop and close the position so the test
    # leaves the sandbox in a clean state for the next run.
    try:
        await sandbox_client.cancel_order(stop["order_id"], TEST_SYMBOL)
        await sandbox_client.close_position(TEST_SYMBOL)
    except Exception as e:
        # Cleanup best-effort; the test's assertion has already passed.
        print(f"[EXEC-8 sandbox] Cleanup warning (non-fatal): {e}")
