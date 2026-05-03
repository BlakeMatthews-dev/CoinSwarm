"""
Tests for ROLE-1a: derive_dominant_role + graduation stamping.

16 tests covering:
  - Pure-function tests for derive_dominant_role (13 tests)
  - Graduation stamping on AgentTemplate via _graduate_template (3 tests)

No database required. Graduation tests use AsyncMock sessions.

Regime key mapping used by derive_dominant_role:
  offensive axis : "bull", "blowoff"
  defensive axis : "bear", "crash"
  specialist pool: "sideways", "volatile", "recovery", "random"
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from Fast_Swarm.System.Services.crucible_test_service import (
    CrucibleTestService,
    derive_dominant_role,
)

# =============================================================================
# Section 1 -- Pure function tests for derive_dominant_role
# =============================================================================


class TestDeriveRole:

    def test_bull_dominant_returns_offensive(self):
        scores = {"bull": 25.0, "bear": -2.0, "sideways": 3.0, "volatile": 5.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "offensive"
        assert specialist is None

    def test_bear_dominant_returns_defensive(self):
        scores = {"bull": 2.0, "bear": 18.0, "sideways": 4.0, "volatile": 3.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "defensive"
        assert specialist is None

    def test_bear_positive_bull_negative_returns_defensive(self):
        scores = {"bull": -8.0, "bear": 5.0, "sideways": 1.0, "volatile": 0.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "defensive"
        assert specialist is None

    def test_bull_positive_bear_negative_returns_offensive(self):
        scores = {"bull": 15.0, "bear": -3.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "offensive"
        assert specialist is None

    def test_sideways_dominant_returns_regime_specialist(self):
        scores = {"bull": 4.0, "bear": 3.0, "sideways": 22.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "regime_specialist"
        assert specialist == "sideways"

    def test_volatile_dominant_returns_regime_specialist(self):
        scores = {"bull": 3.0, "bear": 2.0, "volatile": 18.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "regime_specialist"
        assert specialist == "volatile"

    def test_balanced_returns_generalist(self):
        scores = {"bull": 8.0, "bear": 7.0, "sideways": 6.0, "volatile": 9.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "generalist"
        assert specialist is None

    def test_all_negative_returns_defensive(self):
        # Defensive is the safe fallback: capital preservation is least-worst.
        scores = {"bull": -15.0, "bear": -3.0, "crash": -8.0, "sideways": -5.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "defensive"
        assert specialist is None

    def test_empty_scores_returns_generalist(self):
        role, specialist = derive_dominant_role({})
        assert role == "generalist"
        assert specialist is None

    def test_none_values_handled_as_zero(self):
        # bull=None is treated as absent (0) => offensive=0, defensive=5 => defensive
        scores = {"bull": None, "bear": 5.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "defensive"
        assert specialist is None

    def test_below_threshold_returns_generalist(self):
        # bull=10, bear=8: 10 > 8*1.5=12? No. 8 > 10*1.5=15? No. -> generalist
        scores = {"bull": 10.0, "bear": 8.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "generalist"
        assert specialist is None

    def test_exactly_at_threshold_returns_generalist(self):
        # 15 > 10 * 1.5 = 15 is NOT strictly greater -> generalist
        scores = {"bull": 15.0, "bear": 10.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "generalist"
        assert specialist is None

    def test_specialist_regime_name_returned(self):
        # Verify the specialist_regime string equals the regime key
        scores = {"bull": 2.0, "bear": 1.0, "recovery": 20.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "regime_specialist"
        assert specialist == "recovery"

    def test_blowoff_counts_as_offensive(self):
        # blowoff is in the offensive axis even without bull
        scores = {"blowoff": 18.0, "bear": 3.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "offensive"
        assert specialist is None

    def test_crash_counts_as_defensive(self):
        # crash is in the defensive axis even without bear
        scores = {"bull": 2.0, "crash": 20.0}
        role, specialist = derive_dominant_role(scores)
        assert role == "defensive"
        assert specialist is None


# =============================================================================
# Section 2 -- Graduation stamping on AgentTemplate
# =============================================================================


def _mock_entry(regime_scores: dict, entry_id: int = 1, agent_id: str = "agent-abc"):
    entry = MagicMock()
    entry.id = entry_id
    entry.agent_id = agent_id
    entry.overall_fitness = 10.0
    entry.regime_scores = regime_scores
    return entry


def _mock_template(template_id: str = "tmpl-001"):
    tmpl = MagicMock()
    tmpl.template_id = template_id
    tmpl.dominant_role = "generalist"  # default before graduation
    tmpl.specialist_regime = None
    return tmpl


def _mock_session_returning_template(template):
    session = AsyncMock()
    exec_result = MagicMock()
    exec_result.first.return_value = template
    session.exec = AsyncMock(return_value=exec_result)
    session.add = MagicMock()
    return session


class TestRoleOnTemplate:

    @pytest.mark.asyncio
    async def test_graduation_stamps_dominant_role_on_template(self):
        entry = _mock_entry({"bull": 25.0, "bear": -2.0})
        template = _mock_template()
        session = _mock_session_returning_template(template)

        svc = CrucibleTestService()
        result = await svc._graduate_template(session, entry)

        assert result is True
        assert template.dominant_role == "offensive"
        assert template.specialist_regime is None

    @pytest.mark.asyncio
    async def test_generalist_template_when_scores_balanced(self):
        entry = _mock_entry({"bull": 8.0, "bear": 7.0, "sideways": 6.0})
        template = _mock_template()
        session = _mock_session_returning_template(template)

        svc = CrucibleTestService()
        await svc._graduate_template(session, entry)

        assert template.dominant_role == "generalist"
        assert template.specialist_regime is None

    @pytest.mark.asyncio
    async def test_specialist_regime_none_for_non_specialist(self):
        # A defensive agent has specialist_regime=None
        entry = _mock_entry({"bear": 18.0, "bull": 2.0})
        template = _mock_template()
        session = _mock_session_returning_template(template)

        svc = CrucibleTestService()
        await svc._graduate_template(session, entry)

        assert template.dominant_role == "defensive"
        assert template.specialist_regime is None
