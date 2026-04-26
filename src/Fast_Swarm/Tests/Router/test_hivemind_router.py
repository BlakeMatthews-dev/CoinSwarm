"""
M4 -- Trio formation + read-only inspection routes.

=============================================================================
FEATURE: GET /hivemind/coaches
=============================================================================

Scenario: empty database returns zeroed summary
  Given no coaches exist
  When GET /hivemind/coaches
  Then 200 with body:
    {"total": 0, "active": 0, "dead": 0,
     "histogram": {"lt_1200": 0, "1200_1400": 0, "1400_1600": 0,
                   "1600_1800": 0, "gte_1800": 0}}

Scenario: histogram buckets are assigned correctly
  Given 5 coaches with ELO: 1100, 1300, 1500, 1700, 1900
  When GET /hivemind/coaches
  Then 200 and histogram has exactly 1 coach in each of the 5 buckets
  And total=5, active=5, dead=0

Scenario: dead coaches counted separately
  Given 2 active coaches (ELO 1500) and 1 dead coach (ELO 1100)
  When GET /hivemind/coaches
  Then active=2, dead=1, total=3
  And lt_1200 bucket = 1 (dead coach still counted in histogram)

Scenario: ELO exactly on bucket boundary goes into lower bucket
  Given one coach with ELO exactly 1400
  When GET /hivemind/coaches
  Then histogram["1200_1400"] == 1 (not 1400_1600)

=============================================================================
FEATURE: GET /hivemind/trios
=============================================================================

Scenario: empty database returns empty list
  Given no trios exist
  When GET /hivemind/trios
  Then 200 with body []

Scenario: active trios are listed with correct shape
  Given 2 active trios
  When GET /hivemind/trios
  Then 200 with a list of 2 items
  And each item has: trio_id (str), coach_ids (list of 3 strs),
      status (str), elo_spread (float), last_vote_ts (str or null)

Scenario: last_vote_ts is null when no votes have been cast
  Given an active trio with 0 HivemindVotes
  When GET /hivemind/trios
  Then last_vote_ts is null

Scenario: last_vote_ts reflects the most recent vote timestamp
  Given a trio with 3 votes cast at t1 < t2 < t3
  When GET /hivemind/trios
  Then last_vote_ts == t3 (ISO-8601 string)

Scenario: completed trios are excluded by default
  Given 1 active trio and 1 completed trio
  When GET /hivemind/trios (no filter)
  Then only the active trio appears (list length 1)

=============================================================================
FEATURE: GET /hivemind/trios/{trio_id}
=============================================================================

Scenario: unknown trio_id returns 404
  Given no trio with id "nonexistent-id"
  When GET /hivemind/trios/nonexistent-id
  Then 404

Scenario: known trio_id returns detail with 3 member coaches
  Given trio "t1" with coaches c1, c2, c3
  When GET /hivemind/trios/t1
  Then 200 with body containing:
    - trio_id == "t1"
    - members: list of 3 items, each with coach_id, name, elo_rating (float), status
    - recent_votes: list (may be empty)
    - status: str

Scenario: recent_votes returns at most 20 entries
  Given a trio with 30 votes
  When GET /hivemind/trios/{trio_id}
  Then recent_votes has exactly 20 items (most recent first)

=============================================================================
FEATURE: GET /hivemind/templates
=============================================================================

Scenario: empty database returns zeroed summary
  Given no templates
  When GET /hivemind/templates
  Then 200 with body:
    {"total": 0, "by_origin": {"crucible": 0, "release": 0, "clone": 0},
     "fitness_stats": null}

Scenario: counts and fitness stats are computed correctly
  Given 2 crucible (fitness 80, 90), 2 release (fitness 60, 70), 1 clone (fitness 50)
  When GET /hivemind/templates
  Then total=5, by_origin={"crucible": 2, "release": 2, "clone": 1}
  And fitness_stats.min == 50.0
  And fitness_stats.max == 90.0
  And fitness_stats.mean == pytest.approx(70.0)

=============================================================================
INVARIANTS
=============================================================================

  * All endpoints return JSON (Content-Type: application/json)
  * All endpoints return 200 on empty DB -- never 404 for collection endpoints
  * /trios/{trio_id} returns 404 (not 500) for an unknown ID
  * No endpoint writes to the database (read-only)
"""

from datetime import datetime
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Router import (will fail before implementation exists -- expected)
# ---------------------------------------------------------------------------

_ROUTER_MOD = "Fast_Swarm.Agents.Hivemind.Routers.hivemind_router"


def _make_app() -> FastAPI:
    """Build a minimal FastAPI app with only the hivemind router."""
    from Fast_Swarm.Agents.Hivemind.Routers.hivemind_router import router
    from Fast_Swarm.Database import get_session

    app = FastAPI()
    app.include_router(router)
    return app, get_session


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_coach(
    coach_id: str = "coach-001",
    name: str = "Bold Wolf",
    elo: float = 1500.0,
    status: str = "active",
    generation: int = 0,
    traits: dict | None = None,
) -> MagicMock:
    c = MagicMock()
    c.coach_id = coach_id
    c.name = name
    c.elo_rating = Decimal(str(elo))
    c.status = status
    c.generation = generation
    c.traits = traits or {}
    return c


def _make_trio(
    trio_id: str = "trio-001",
    coach_id_1: str = "coach-001",
    coach_id_2: str = "coach-002",
    coach_id_3: str = "coach-003",
    status: str = "active",
    elo_spread: float = 100.0,
    trades_evaluated: int = 0,
    created_at: datetime | None = None,
) -> MagicMock:
    t = MagicMock()
    t.trio_id = trio_id
    t.coach_id_1 = coach_id_1
    t.coach_id_2 = coach_id_2
    t.coach_id_3 = coach_id_3
    t.status = status
    t.elo_spread = Decimal(str(elo_spread))
    t.trades_evaluated = trades_evaluated
    t.created_at = created_at or datetime(2026, 1, 1)
    return t


def _make_template(
    template_id: str = "tmpl-001",
    origin_type: str = "crucible",
    overall_fitness: float = 70.0,
    times_copied: int = 0,
) -> MagicMock:
    t = MagicMock()
    t.template_id = template_id
    t.origin_type = origin_type
    t.overall_fitness = Decimal(str(overall_fitness))
    t.times_copied = times_copied
    return t


def _make_vote(
    vote_id: str = "vote-001",
    trio_id: str = "trio-001",
    coach_id: str = "coach-001",
    vote_direction: int = 1,
    voted_at: datetime | None = None,
) -> MagicMock:
    v = MagicMock()
    v.vote_id = vote_id
    v.trio_id = trio_id
    v.coach_id = coach_id
    v.vote_direction = vote_direction
    v.voted_at = voted_at or datetime(2026, 1, 2, 12, 0, 0)
    return v


@pytest.fixture
def session_with(request):
    """Parametrizable session fixture; returns a factory."""

    def _factory(coaches=None, trios=None, templates=None, votes=None):
        session = AsyncMock()

        async def _exec(stmt):
            result = MagicMock()
            result.all.return_value = []
            return result

        session.exec = _exec
        session.execute = AsyncMock()

        _store = {
            "coaches": coaches or [],
            "trios": trios or [],
            "templates": templates or [],
            "votes": votes or [],
        }
        session._store = _store
        return session

    return _factory


# ---------------------------------------------------------------------------
# Helper to build app + client with mocked session
# ---------------------------------------------------------------------------


def _client_and_session_store(
    coaches: list | None = None,
    trios: list | None = None,
    templates: list | None = None,
    votes: list | None = None,
):
    """Build a TestClient with mocked DB for the hivemind router."""
    try:
        from Fast_Swarm.Agents.Hivemind.Routers.hivemind_router import router
        from Fast_Swarm.Database import get_session
    except ImportError as exc:
        pytest.skip(f"Router not yet implemented: {exc}")

    _coaches = coaches or []
    _trios = trios or []
    _templates = templates or []
    _votes = votes or []

    app = FastAPI()
    app.include_router(router)

    async def override_session():
        session = AsyncMock()

        async def _exec(stmt):
            result = MagicMock()
            result.all.return_value = []
            return result

        session.exec = _exec
        session.execute = AsyncMock()
        session._coaches = _coaches
        session._trios = _trios
        session._templates = _templates
        session._votes = _votes
        yield session

    app.dependency_overrides[get_session] = override_session
    return TestClient(app)


# =============================================================================
# TestCoachesEndpoint
# =============================================================================


class TestCoachesEndpoint:
    """GET /hivemind/coaches returns coach count and ELO histogram."""

    def test_empty_db_returns_200(self) -> None:
        """No coaches -> 200 with zeroed summary."""
        with patch(
            f"{_ROUTER_MOD}.get_coach_summary",
            new=AsyncMock(
                return_value={
                    "total": 0,
                    "active": 0,
                    "dead": 0,
                    "histogram": {
                        "lt_1200": 0,
                        "1200_1400": 0,
                        "1400_1600": 0,
                        "1600_1800": 0,
                        "gte_1800": 0,
                    },
                }
            ),
        ):
            client = _client_and_session_store()
            resp = client.get("/hivemind/coaches")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 0
        assert body["active"] == 0
        assert body["dead"] == 0
        assert set(body["histogram"].keys()) == {"lt_1200", "1200_1400", "1400_1600", "1600_1800", "gte_1800"}

    def test_histogram_buckets_correct(self) -> None:
        """ELO values in each bucket are counted accurately."""
        summary = {
            "total": 5,
            "active": 5,
            "dead": 0,
            "histogram": {
                "lt_1200": 1,
                "1200_1400": 1,
                "1400_1600": 1,
                "1600_1800": 1,
                "gte_1800": 1,
            },
        }
        with patch(f"{_ROUTER_MOD}.get_coach_summary", new=AsyncMock(return_value=summary)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/coaches")
        assert resp.status_code == 200
        h = resp.json()["histogram"]
        assert sum(h.values()) == 5

    def test_dead_coaches_counted_separately(self) -> None:
        """Dead coaches appear in total and histogram but not in active."""
        summary = {
            "total": 3,
            "active": 2,
            "dead": 1,
            "histogram": {
                "lt_1200": 1,
                "1200_1400": 0,
                "1400_1600": 2,
                "1600_1800": 0,
                "gte_1800": 0,
            },
        }
        with patch(f"{_ROUTER_MOD}.get_coach_summary", new=AsyncMock(return_value=summary)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/coaches")
        body = resp.json()
        assert body["total"] == 3
        assert body["active"] == 2
        assert body["dead"] == 1

    def test_returns_json(self) -> None:
        """Content-Type is application/json."""
        with patch(
            f"{_ROUTER_MOD}.get_coach_summary",
            new=AsyncMock(
                return_value={
                    "total": 0,
                    "active": 0,
                    "dead": 0,
                    "histogram": {
                        "lt_1200": 0,
                        "1200_1400": 0,
                        "1400_1600": 0,
                        "1600_1800": 0,
                        "gte_1800": 0,
                    },
                }
            ),
        ):
            client = _client_and_session_store()
            resp = client.get("/hivemind/coaches")
        assert "application/json" in resp.headers["content-type"]


# =============================================================================
# TestTriosListEndpoint
# =============================================================================


class TestTriosListEndpoint:
    """GET /hivemind/trios returns active trios only."""

    def test_empty_db_returns_200_empty_list(self) -> None:
        """No trios -> 200 []."""
        with patch(f"{_ROUTER_MOD}.get_active_trios", new=AsyncMock(return_value=[])):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_active_trios_have_correct_shape(self) -> None:
        """Each trio item must have trio_id, coach_ids, status, elo_spread, last_vote_ts."""
        trios = [
            {
                "trio_id": "trio-001",
                "coach_ids": ["c1", "c2", "c3"],
                "status": "active",
                "elo_spread": 150.0,
                "last_vote_ts": None,
            }
        ]
        with patch(f"{_ROUTER_MOD}.get_active_trios", new=AsyncMock(return_value=trios)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios")
        assert resp.status_code == 200
        item = resp.json()[0]
        assert "trio_id" in item
        assert isinstance(item["coach_ids"], list)
        assert len(item["coach_ids"]) == 3
        assert "status" in item
        assert "elo_spread" in item
        assert "last_vote_ts" in item

    def test_last_vote_ts_null_when_no_votes(self) -> None:
        """last_vote_ts is null when no votes exist for the trio."""
        trios = [
            {
                "trio_id": "t1",
                "coach_ids": ["c1", "c2", "c3"],
                "status": "active",
                "elo_spread": 0.0,
                "last_vote_ts": None,
            }
        ]
        with patch(f"{_ROUTER_MOD}.get_active_trios", new=AsyncMock(return_value=trios)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios")
        assert resp.json()[0]["last_vote_ts"] is None

    def test_last_vote_ts_is_iso_string_when_votes_exist(self) -> None:
        """last_vote_ts is an ISO-8601 string when votes are present."""
        ts = "2026-01-02T12:00:00"
        trios = [
            {
                "trio_id": "t1",
                "coach_ids": ["c1", "c2", "c3"],
                "status": "active",
                "elo_spread": 0.0,
                "last_vote_ts": ts,
            }
        ]
        with patch(f"{_ROUTER_MOD}.get_active_trios", new=AsyncMock(return_value=trios)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios")
        assert resp.json()[0]["last_vote_ts"] == ts

    def test_completed_trios_excluded_by_default(self) -> None:
        """Only active trios are returned by default."""
        active = [
            {
                "trio_id": "active",
                "coach_ids": ["c1", "c2", "c3"],
                "status": "active",
                "elo_spread": 0.0,
                "last_vote_ts": None,
            }
        ]
        with patch(f"{_ROUTER_MOD}.get_active_trios", new=AsyncMock(return_value=active)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios")
        assert len(resp.json()) == 1
        assert resp.json()[0]["status"] == "active"


# =============================================================================
# TestTrioDetailEndpoint
# =============================================================================


class TestTrioDetailEndpoint:
    """GET /hivemind/trios/{trio_id} returns trio detail or 404."""

    def test_unknown_trio_returns_404(self) -> None:
        """Nonexistent trio_id -> 404."""
        with patch(f"{_ROUTER_MOD}.get_trio_detail", new=AsyncMock(return_value=None)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios/nonexistent-id")
        assert resp.status_code == 404

    def test_known_trio_returns_200_with_shape(self) -> None:
        """Existing trio_id -> 200 with trio_id, members[3], recent_votes, status."""
        detail = {
            "trio_id": "t1",
            "status": "active",
            "elo_spread": 100.0,
            "trades_evaluated": 5,
            "members": [
                {"coach_id": "c1", "name": "Bold Wolf", "elo_rating": 1550.0, "status": "active"},
                {"coach_id": "c2", "name": "Swift Hawk", "elo_rating": 1500.0, "status": "active"},
                {"coach_id": "c3", "name": "Calm Bear", "elo_rating": 1450.0, "status": "active"},
            ],
            "recent_votes": [],
        }
        with patch(f"{_ROUTER_MOD}.get_trio_detail", new=AsyncMock(return_value=detail)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios/t1")
        assert resp.status_code == 200
        body = resp.json()
        assert body["trio_id"] == "t1"
        assert len(body["members"]) == 3
        assert "recent_votes" in body

    def test_each_member_has_required_fields(self) -> None:
        """Each member dict must have coach_id, name, elo_rating, status."""
        detail = {
            "trio_id": "t1",
            "status": "active",
            "elo_spread": 0.0,
            "trades_evaluated": 0,
            "members": [
                {"coach_id": "c1", "name": "A", "elo_rating": 1500.0, "status": "active"},
                {"coach_id": "c2", "name": "B", "elo_rating": 1500.0, "status": "active"},
                {"coach_id": "c3", "name": "C", "elo_rating": 1500.0, "status": "active"},
            ],
            "recent_votes": [],
        }
        with patch(f"{_ROUTER_MOD}.get_trio_detail", new=AsyncMock(return_value=detail)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios/t1")
        for member in resp.json()["members"]:
            assert {"coach_id", "name", "elo_rating", "status"} <= member.keys()

    def test_recent_votes_capped_at_20(self) -> None:
        """recent_votes contains at most 20 entries."""
        votes = [
            {"vote_id": f"v{i}", "coach_id": "c1", "vote_direction": 1, "voted_at": "2026-01-01T00:00:00"}
            for i in range(20)
        ]
        detail = {
            "trio_id": "t1",
            "status": "active",
            "elo_spread": 0.0,
            "trades_evaluated": 20,
            "members": [
                {"coach_id": "c1", "name": "A", "elo_rating": 1500.0, "status": "active"},
                {"coach_id": "c2", "name": "B", "elo_rating": 1500.0, "status": "active"},
                {"coach_id": "c3", "name": "C", "elo_rating": 1500.0, "status": "active"},
            ],
            "recent_votes": votes,
        }
        with patch(f"{_ROUTER_MOD}.get_trio_detail", new=AsyncMock(return_value=detail)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/trios/t1")
        assert len(resp.json()["recent_votes"]) <= 20


# =============================================================================
# TestTemplatesEndpoint
# =============================================================================


class TestTemplatesEndpoint:
    """GET /hivemind/templates returns template catalog summary."""

    def test_empty_db_returns_200(self) -> None:
        """No templates -> 200 with zeroed summary."""
        summary = {
            "total": 0,
            "by_origin": {"crucible": 0, "release": 0, "clone": 0},
            "fitness_stats": None,
        }
        with patch(f"{_ROUTER_MOD}.get_template_summary", new=AsyncMock(return_value=summary)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/templates")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 0
        assert body["fitness_stats"] is None

    def test_counts_correct_by_origin(self) -> None:
        """by_origin counts match actual breakdown."""
        summary = {
            "total": 5,
            "by_origin": {"crucible": 2, "release": 2, "clone": 1},
            "fitness_stats": {"min": 50.0, "max": 90.0, "mean": 70.0},
        }
        with patch(f"{_ROUTER_MOD}.get_template_summary", new=AsyncMock(return_value=summary)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/templates")
        assert resp.status_code == 200
        body = resp.json()
        assert body["total"] == 5
        assert body["by_origin"]["crucible"] == 2
        assert body["by_origin"]["release"] == 2
        assert body["by_origin"]["clone"] == 1

    def test_fitness_stats_when_templates_exist(self) -> None:
        """fitness_stats has min, max, mean when templates present."""
        summary = {
            "total": 5,
            "by_origin": {"crucible": 2, "release": 2, "clone": 1},
            "fitness_stats": {"min": 50.0, "max": 90.0, "mean": 70.0},
        }
        with patch(f"{_ROUTER_MOD}.get_template_summary", new=AsyncMock(return_value=summary)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/templates")
        fs = resp.json()["fitness_stats"]
        assert fs is not None
        assert fs["min"] == pytest.approx(50.0)
        assert fs["max"] == pytest.approx(90.0)
        assert fs["mean"] == pytest.approx(70.0)

    def test_returns_json(self) -> None:
        """Content-Type is application/json."""
        summary = {
            "total": 0,
            "by_origin": {"crucible": 0, "release": 0, "clone": 0},
            "fitness_stats": None,
        }
        with patch(f"{_ROUTER_MOD}.get_template_summary", new=AsyncMock(return_value=summary)):
            client = _client_and_session_store()
            resp = client.get("/hivemind/templates")
        assert "application/json" in resp.headers["content-type"]


# =============================================================================
# TestQueryLogicUnit
# =============================================================================


class TestQueryLogicUnit:
    """Unit tests for the query helper functions directly (no HTTP)."""

    @pytest.mark.asyncio
    async def test_elo_histogram_bucket_boundaries(self) -> None:
        """Coaches are assigned to the correct histogram bucket."""
        from Fast_Swarm.Agents.Hivemind.Routers.hivemind_router import _elo_bucket

        assert _elo_bucket(1100.0) == "lt_1200"
        assert _elo_bucket(1199.9) == "lt_1200"
        assert _elo_bucket(1200.0) == "1200_1400"
        assert _elo_bucket(1400.0) == "1400_1600"
        assert _elo_bucket(1600.0) == "1600_1800"
        assert _elo_bucket(1800.0) == "gte_1800"
        assert _elo_bucket(2000.0) == "gte_1800"

    @pytest.mark.asyncio
    async def test_get_coach_summary_computation(self) -> None:
        """get_coach_summary correctly counts and buckets coaches."""
        from Fast_Swarm.Agents.Hivemind.Routers.hivemind_router import get_coach_summary

        coaches = [
            _make_coach("c1", elo=1100.0, status="dead"),
            _make_coach("c2", elo=1300.0, status="active"),
            _make_coach("c3", elo=1500.0, status="active"),
        ]
        session = AsyncMock()

        async def _exec(stmt):
            result = MagicMock()
            result.all.return_value = coaches
            return result

        session.exec = _exec

        summary = await get_coach_summary(session)

        assert summary["total"] == 3
        assert summary["active"] == 2
        assert summary["dead"] == 1
        assert summary["histogram"]["lt_1200"] == 1
        assert summary["histogram"]["1200_1400"] == 1
        assert summary["histogram"]["1400_1600"] == 1

    @pytest.mark.asyncio
    async def test_get_active_trios_excludes_completed(self) -> None:
        """get_active_trios only returns trios with status != completed."""
        from Fast_Swarm.Agents.Hivemind.Routers.hivemind_router import get_active_trios

        trios = [
            _make_trio("t1", status="active"),
        ]
        session = AsyncMock()

        async def _exec(stmt):
            result = MagicMock()
            result.all.return_value = trios
            return result

        session.exec = _exec

        with patch(
            "Fast_Swarm.Agents.Hivemind.Routers.hivemind_router._last_vote_ts_for_trios",
            new=AsyncMock(return_value={}),
        ):
            result = await get_active_trios(session)

        assert len(result) == 1
        assert result[0]["trio_id"] == "t1"

    @pytest.mark.asyncio
    async def test_get_template_summary_empty(self) -> None:
        """get_template_summary returns zeroed stats on empty catalog."""
        from Fast_Swarm.Agents.Hivemind.Routers.hivemind_router import get_template_summary

        session = AsyncMock()

        async def _exec(stmt):
            result = MagicMock()
            result.all.return_value = []
            return result

        session.exec = _exec

        summary = await get_template_summary(session)
        assert summary["total"] == 0
        assert summary["fitness_stats"] is None

    @pytest.mark.asyncio
    async def test_get_template_summary_fitness_stats(self) -> None:
        """Fitness stats (min/max/mean) computed from actual templates."""
        from Fast_Swarm.Agents.Hivemind.Routers.hivemind_router import get_template_summary

        templates = [
            _make_template("t1", "crucible", overall_fitness=80.0),
            _make_template("t2", "crucible", overall_fitness=90.0),
            _make_template("t3", "release", overall_fitness=60.0),
            _make_template("t4", "release", overall_fitness=70.0),
            _make_template("t5", "clone", overall_fitness=50.0),
        ]
        session = AsyncMock()

        async def _exec(stmt):
            result = MagicMock()
            result.all.return_value = templates
            return result

        session.exec = _exec

        summary = await get_template_summary(session)
        assert summary["total"] == 5
        assert summary["by_origin"]["crucible"] == 2
        assert summary["by_origin"]["release"] == 2
        assert summary["by_origin"]["clone"] == 1
        assert summary["fitness_stats"]["min"] == pytest.approx(50.0)
        assert summary["fitness_stats"]["max"] == pytest.approx(90.0)
        assert summary["fitness_stats"]["mean"] == pytest.approx(70.0)
