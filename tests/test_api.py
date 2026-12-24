"""The Vercel function's HTTP surface (deployment plan Phases 2 and 5).

The engine is already covered by its own tests; what is new here is the adapter:
the response envelope the frontend is written against, the out-of-scope branch,
and the error mapping that has to keep a dead model id distinguishable from an
outage across the wire.

`dataset` is patched to the shared fixture so these stay fast and do not depend
on the committed Parquet artifact.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.index import app
from src.config import Settings, get_settings
from src.engine.llm import ModelNotFoundError
from src.models import RecommendationResult
from tests.fixtures.restaurants import sample_restaurants

CUTS = {"low_max": 300.0, "medium_max": 500.0}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("api.index.dataset", lambda: (sample_restaurants(), CUTS))
    return TestClient(app)


@pytest.fixture
def no_key(monkeypatch):
    """A deployment whose GROQ_API_KEY was never set: fallback, not an error."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# --------------------------------------------------------------------------
# /api/options -- what the form is built from
# --------------------------------------------------------------------------


def test_options_are_derived_from_the_dataset(client):
    body = client.get("/api/options").json()
    assert "Koramangala" in body["neighbourhoods"]
    assert "Italian" in body["cuisines"]
    assert body["restaurant_count"] == len(sample_restaurants())
    assert body["neighbourhood_count"] == sample_restaurants()["location"].nunique()


def test_options_budgets_carry_value_and_label(client):
    budgets = client.get("/api/options").json()["budgets"]
    assert budgets[0]["value"] is None, "the 'any budget' option maps to no tier"
    assert {b["value"] for b in budgets} == {None, "low", "medium", "high"}
    assert any("300" in b["label"] for b in budgets), "bands quote the ingested cuts"


def test_both_mount_spellings_answer(client):
    """Vercel's docs disagree on whether /api is stripped by the mount."""
    assert client.get("/api/options").status_code == 200
    assert client.get("/options").status_code == 200


# --------------------------------------------------------------------------
# /api/recommend
# --------------------------------------------------------------------------


def test_empty_preferences_are_a_valid_query(client, no_key):
    """An untouched form means "no preference", not a validation error (5.1)."""
    body = client.post("/api/recommend", json={}).json()
    assert body["out_of_scope"] is None
    assert body["result"]["recommendations"]


def test_out_of_scope_location_is_its_own_branch(client):
    """Distinct from an empty result: "not Bangalore" ≠ "nothing matched"."""
    body = client.post("/api/recommend", json={"location": "Delhi"}).json()
    assert body["result"] is None
    assert body["out_of_scope"]["query"] == "Delhi"
    assert "Bangalore" in body["out_of_scope"]["message"]
    # The wire carries no markdown: a client would render the asterisks.
    assert "**" not in body["out_of_scope"]["message"]


def test_a_typo_still_resolves_rather_than_falling_out_of_scope(client, no_key):
    body = client.post("/api/recommend", json={"location": "Koramangla"}).json()
    assert body["out_of_scope"] is None


def test_missing_key_degrades_to_labelled_fallback(client, no_key):
    body = client.post("/api/recommend", json={"min_rating": 4.0}).json()
    assert body["result"]["source"] == "fallback"
    assert body["result"]["recommendations"]


def test_response_matches_the_result_model(client, no_key):
    """The envelope is the frontend's contract; validate it, don't assume it."""
    body = client.post("/api/recommend", json={}).json()
    RecommendationResult.model_validate(body["result"])


def test_invalid_rating_is_rejected_by_the_model_not_the_route(client):
    assert client.post("/api/recommend", json={"min_rating": 9}).status_code == 422


# --------------------------------------------------------------------------
# Error mapping
# --------------------------------------------------------------------------


def test_retired_model_id_is_attributable(client, monkeypatch):
    """Architecture §9: a dead id must not look like a transient outage."""
    def boom(*args, **kwargs):
        raise ModelNotFoundError("model `openai/gpt-oss-120b` does not exist")

    monkeypatch.setattr("api.index.get_recommendations", boom)
    response = client.post("/api/recommend", json={})
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "does not exist" in detail
    assert "deprecations" in detail, "names the fix, not just the fault"


def test_unexpected_failure_does_not_leak_internals(client, monkeypatch):
    """Edge case 5.5 at the HTTP boundary."""
    def boom(*args, **kwargs):
        raise RuntimeError("psycopg2.OperationalError at 10.0.0.4:5432")

    monkeypatch.setattr("api.index.get_recommendations", boom)
    response = client.post("/api/recommend", json={})
    assert response.status_code == 500
    assert "10.0.0.4" not in response.text
    assert "went wrong" in response.json()["detail"]


def test_missing_parquet_names_the_fix(client, monkeypatch):
    def boom(*args, **kwargs):
        raise FileNotFoundError(
            "data/processed/restaurants.parquet not found. Build it first with: "
            "python scripts/ingest.py"
        )

    monkeypatch.setattr("api.index.get_recommendations", boom)
    response = client.post("/api/recommend", json={})
    assert response.status_code == 500
    assert "scripts/ingest.py" in response.json()["detail"]
