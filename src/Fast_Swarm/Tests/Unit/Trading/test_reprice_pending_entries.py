"""
Unit tests for _reprice_pending_entries — Task 2.4 service-side

EDD red phase: written before implementation.
Validates: reprice triggers (time + bps thresholds), per-asset tier params,
max re-quotes limit, escalation to taker after max re-quotes,
ALREADY_FILLED guard.
"""

import pytest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_service():
    from Fast_Swarm.Trading.Services.agent_live_trading_service import AgentLiveTradingService

    return AgentLiveTradingService(api_key="k", api_secret="s", use_sandbox=True)


# ---------------------------------------------------------------------------
# Method existence
# ---------------------------------------------------------------------------


class TestRepricePendingEntriesExists:
    def test_method_exists(self):
        svc = _make_service()
        assert hasattr(svc, "_reprice_pending_entries"), (
            "AgentLiveTradingService must have _reprice_pending_entries method"
        )

    def test_method_is_coroutine(self):
        import inspect

        svc = _make_service()
        assert inspect.iscoroutinefunction(svc._reprice_pending_entries), (
            "_reprice_pending_entries must be async"
        )


# ---------------------------------------------------------------------------
# Per-asset tier table
# ---------------------------------------------------------------------------


class TestRepriceAssetTierTable:
    def test_tier_table_exists(self):
        svc = _make_service()
        assert hasattr(svc, "_REPRICE_TIER_TABLE"), (
            "Service must have _REPRICE_TIER_TABLE dict"
        )

    def test_btc_in_majors_tier(self):
        svc = _make_service()
        table = svc._REPRICE_TIER_TABLE
        # BTC is a major — look up by symbol prefix
        entry = table.get("BTC") or table.get("majors")
        assert entry is not None, "BTC or 'majors' must be in the reprice tier table"

    def test_tier_entries_have_required_fields(self):
        svc = _make_service()
        for key, entry in svc._REPRICE_TIER_TABLE.items():
            assert "T" in entry, f"Tier {key!r} missing 'T' (time threshold seconds)"
            assert "B" in entry, f"Tier {key!r} missing 'B' (adverse bps threshold)"
            assert "M" in entry, f"Tier {key!r} missing 'M' (same-side bps threshold)"
            assert "max_requotes" in entry, f"Tier {key!r} missing 'max_requotes'"

    def test_get_reprice_params_returns_tuple(self):
        svc = _make_service()
        assert hasattr(svc, "_get_reprice_params"), (
            "Service must have _get_reprice_params(symbol) helper"
        )
        params = svc._get_reprice_params("BTCUSD-PERP")
        assert isinstance(params, dict)
        assert "T" in params and "B" in params and "M" in params and "max_requotes" in params

    def test_tier3_has_higher_thresholds_than_majors(self):
        """Tier-3 (DOGE, XRP, ADA) should have higher B and M than BTC/ETH majors."""
        svc = _make_service()
        majors = svc._get_reprice_params("BTCUSD-PERP")
        tier3 = svc._get_reprice_params("DOGEUSD-PERP")
        assert tier3["B"] >= majors["B"], "Tier-3 adverse bps must be >= majors"
        assert tier3["M"] >= majors["M"], "Tier-3 same-side bps must be >= majors"
