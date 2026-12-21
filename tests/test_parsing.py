"""Parsing, grounding, retry and fallback (architecture §7.4/§7.5)."""

import json

import pandas as pd
import pytest

from src.config import Settings
from src.engine.llm import (
    AuthenticationFailedError,
    EmptyResponseError,
    LLMUnavailableError,
    ModelNotFoundError,
)
from src.engine.parsing import ResponseParseError, extract_json, parse_response
from src.engine.pipeline import get_recommendations
from src.engine.ranking import dataset_mean_rating, rank_deterministic
from src.models import UserPreferences
from tests.fixtures.restaurants import sample_restaurants


@pytest.fixture
def df():
    return sample_restaurants()


@pytest.fixture
def candidates(df):
    return df.head(5).reset_index(drop=True)


@pytest.fixture
def settings(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    return Settings(_env_file=None)


def reply(candidates, count=2, **overrides):
    """A well-formed response naming the first `count` candidates."""
    recs = []
    for position in range(count):
        row = candidates.iloc[position]
        recs.append(
            {
                "id": position,
                "name": row["name"],
                "cuisine": row["cuisines"][0],
                "rating": row["rating"] if pd.notna(row["rating"]) else None,
                "cost_for_two": row["cost_for_two"],
                "explanation": f"Specific detail about {row['name']}.",
                **overrides,
            }
        )
    return json.dumps({"summary": "Five solid picks.", "recommendations": recs})


# ---------------------------------------------------------------------------
# JSON extraction -- edge case 4.8
# ---------------------------------------------------------------------------


def test_plain_json_passes_through():
    assert json.loads(extract_json('{"a": 1}')) == {"a": 1}


@pytest.mark.parametrize(
    "wrapped",
    [
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        '```JSON\n{"a": 1}\n```',
        'Here you go:\n```json\n{"a": 1}\n```\nHope that helps!',
    ],
)
def test_code_fences_are_stripped(wrapped):
    """Models add fences regardless of instructions."""
    assert json.loads(extract_json(wrapped)) == {"a": 1}


def test_unfenced_prose_around_json_is_trimmed():
    assert json.loads(extract_json('Sure! {"a": 1} Let me know.')) == {"a": 1}


@pytest.mark.parametrize("empty", ["", "   ", "\n\n"])
def test_empty_response_raises(empty):
    """Edge case 4.7: the call succeeded but produced nothing usable."""
    with pytest.raises(ResponseParseError, match="empty"):
        extract_json(empty)


def test_response_with_no_json_object_raises():
    with pytest.raises(ResponseParseError, match="No JSON object"):
        extract_json("I cannot help with that request.")


# ---------------------------------------------------------------------------
# Schema validation -- edge cases 4.9, 4.10
# ---------------------------------------------------------------------------


def test_valid_response_parses(candidates):
    summary, picks = parse_response(reply(candidates, 2), candidates)
    assert summary == "Five solid picks."
    assert [p.name for p in picks] == candidates["name"].head(2).tolist()


def test_missing_summary_fails_validation(candidates):
    payload = json.loads(reply(candidates, 1))
    del payload["summary"]
    with pytest.raises(ResponseParseError, match="schema"):
        parse_response(json.dumps(payload), candidates)


def test_empty_recommendation_list_fails_validation(candidates):
    """`min_length=1`: an empty list is a failure, not a degenerate success."""
    body = json.dumps({"summary": "none", "recommendations": []})
    with pytest.raises(ResponseParseError, match="schema"):
        parse_response(body, candidates)


def test_more_than_five_recommendations_fails_validation(df):
    """Edge case 4.10: silent truncation would hide a prompt-adherence problem."""
    candidates = df.head(6).reset_index(drop=True)
    with pytest.raises(ResponseParseError, match="schema"):
        parse_response(reply(candidates, 6), candidates)


def test_blank_explanation_fails_validation(candidates):
    with pytest.raises(ResponseParseError, match="schema"):
        parse_response(reply(candidates, 1, explanation=""), candidates)


def test_parse_error_carries_actionable_detail(candidates):
    """The corrective retry needs to tell the model what to fix."""
    with pytest.raises(ResponseParseError) as exc:
        parse_response(json.dumps({"recommendations": []}), candidates)
    assert "schema" in exc.value.detail.lower()


# ---------------------------------------------------------------------------
# Grounding -- edge cases 4.11, 4.12
# ---------------------------------------------------------------------------


def test_hallucinated_entry_is_dropped(candidates):
    """Edge case 4.12: the parser is what actually enforces the prompt's rule."""
    payload = json.loads(reply(candidates, 2))
    payload["recommendations"][1].update({"id": 99, "name": "The Invented Bistro"})
    _, picks = parse_response(json.dumps(payload), candidates)
    assert [p.name for p in picks] == [candidates.iloc[0]["name"]]


def test_all_hallucinated_raises_rather_than_returning_empty(candidates):
    """"All hallucinated" is a failure, not an empty success."""
    payload = json.loads(reply(candidates, 1))
    payload["recommendations"][0].update({"id": None, "name": "Nowhere Cafe"})
    with pytest.raises(ResponseParseError, match="ungrounded"):
        parse_response(json.dumps(payload), candidates)


@pytest.mark.parametrize("drift", ["  {name}  ", "{name}", "{upper}", "{lower}"])
def test_cosmetic_name_drift_is_not_treated_as_hallucination(candidates, drift):
    """Edge case 4.11: trailing space or case difference is drift, not invention."""
    real = candidates.iloc[0]["name"]
    payload = json.loads(reply(candidates, 1))
    payload["recommendations"][0]["name"] = drift.format(
        name=real, upper=real.upper(), lower=real.lower()
    )
    _, picks = parse_response(json.dumps(payload), candidates)
    assert picks[0].name == real  # the dataset spelling, not the model's


def test_missing_id_falls_back_to_name_matching(candidates):
    """A model that drops the id must still work."""
    payload = json.loads(reply(candidates, 1))
    payload["recommendations"][0]["id"] = None
    _, picks = parse_response(json.dumps(payload), candidates)
    assert picks[0].name == candidates.iloc[0]["name"]


def test_id_wins_over_name_for_duplicate_names():
    """The reason `id` exists: chain outlets differ in rating and price."""
    rows = sample_restaurants().head(2).reset_index(drop=True).copy()
    rows.loc[:, "name"] = "Truffles"
    rows.loc[0, "cost_for_two"] = 900.0
    rows.loc[1, "cost_for_two"] = 400.0
    body = json.dumps(
        {
            "summary": "s",
            "recommendations": [
                {
                    "id": 1, "name": "Truffles", "cuisine": "Cafe",
                    "rating": 1.0, "cost_for_two": 1.0, "explanation": "The cheaper outlet.",
                }
            ],
        }
    )
    _, picks = parse_response(body, rows)
    assert picks[0].cost_for_two == 400.0  # candidate 1, not candidate 0


def test_mismatched_id_falls_back_to_the_name(candidates):
    """An id pointing at a different restaurant must not mislabel the row."""
    payload = json.loads(reply(candidates, 1))
    payload["recommendations"][0]["id"] = 3  # a real index, wrong restaurant
    _, picks = parse_response(json.dumps(payload), candidates)
    assert picks[0].name == candidates.iloc[0]["name"]


def test_duplicate_recommendations_are_collapsed(candidates):
    payload = json.loads(reply(candidates, 2))
    payload["recommendations"][1] = dict(payload["recommendations"][0])
    _, picks = parse_response(json.dumps(payload), candidates)
    assert len(picks) == 1


# ---------------------------------------------------------------------------
# Value overwrite -- edge case 4.13
# ---------------------------------------------------------------------------


def test_llm_rating_and_cost_are_overwritten_unconditionally(candidates):
    """The dataset is ground truth; no "only if it looks wrong" heuristic."""
    payload = json.loads(reply(candidates, 1))
    payload["recommendations"][0].update({"rating": 1.1, "cost_for_two": 99999.0})
    _, picks = parse_response(json.dumps(payload), candidates)
    row = candidates.iloc[0]
    assert picks[0].rating == row["rating"]
    assert picks[0].cost_for_two == row["cost_for_two"]


def test_display_fields_are_rejoined_from_the_dataset(candidates):
    """§7.4 step 4: these never went into the prompt, so they come from here."""
    _, picks = parse_response(reply(candidates, 1), candidates)
    row = candidates.iloc[0]
    assert picks[0].address == row["address"]
    assert picks[0].location == row["location"]
    assert picks[0].service_types == list(row["service_types"])
    assert picks[0].votes == int(row["votes"])


def test_unrated_candidate_keeps_a_null_rating(df):
    """An invented rating for a new restaurant must not survive the overwrite."""
    rows = df[df["name"] == "New Leaf Bistro"].reset_index(drop=True)
    payload = json.loads(reply(rows, 1))
    payload["recommendations"][0]["rating"] = 4.9
    _, picks = parse_response(json.dumps(payload), rows)
    assert picks[0].rating is None


def test_unpriced_candidate_keeps_a_null_cost(df):
    rows = df[df["name"] == "Shiro Lounge"].reset_index(drop=True)
    _, picks = parse_response(reply(rows, 1), rows)
    assert picks[0].cost_for_two is None


# ---------------------------------------------------------------------------
# Deterministic fallback -- edge cases 4.16 to 4.18
# ---------------------------------------------------------------------------


def test_fallback_returns_ranked_picks(df):
    summary, picks = rank_deterministic(df, UserPreferences(), dataset_mean_rating(df))
    assert len(picks) == 5
    assert picks[0].name == "Toit"


def test_fallback_labels_itself_as_not_ai_written(df):
    """Edge case 4.19: the label is what keeps the degraded mode honest."""
    summary, _ = rank_deterministic(df, UserPreferences(), dataset_mean_rating(df))
    assert "not written" in summary.lower() or "not by an ai" in summary.lower()


def test_fallback_phrases_an_unrated_restaurant_defensively(df):
    """Edge case 4.18: "rated nan from 0 votes" reads as a data fault."""
    rows = df[df["name"] == "New Leaf Bistro"]
    _, picks = rank_deterministic(rows, UserPreferences(), 4.2)
    assert "not yet established" in picks[0].explanation
    assert "nan" not in picks[0].explanation.lower()
    assert "0 votes" not in picks[0].explanation


def test_fallback_explanation_cites_the_matched_cuisine(df):
    rows = df[df["name"] == "Tuscan Table"]
    _, picks = rank_deterministic(rows, UserPreferences(cuisine="italian"), 4.2)
    assert "Italian" in picks[0].explanation


def test_fallback_handles_zero_votes_without_dividing_by_zero(df):
    """Edge case 4.16: `m > 0` by config keeps `v + m` non-zero."""
    rows = df[df["votes"] == 0]
    assert not rows.empty
    _, picks = rank_deterministic(rows, UserPreferences(), 4.2)
    assert picks[0].rating is None


def test_fallback_on_empty_candidates_returns_nothing(df):
    summary, picks = rank_deterministic(df.iloc[0:0], UserPreferences(), 4.2)
    assert picks == []


def test_fallback_respects_the_recommendation_limit(df):
    _, picks = rank_deterministic(df, UserPreferences(), dataset_mean_rating(df), limit=3)
    assert len(picks) == 3


# ---------------------------------------------------------------------------
# Pipeline -- retry budget and degradation (edge cases 4.3 to 4.6, 4.15)
# ---------------------------------------------------------------------------


def test_pipeline_returns_llm_results_on_the_happy_path(df, settings):
    calls = []

    def fake(messages, **kwargs):
        calls.append(messages)
        candidates, _ = __import__("src.engine.filtering", fromlist=["x"]).filter_candidates(
            df, UserPreferences()
        )
        return reply(candidates, 2)

    result = get_recommendations(UserPreferences(), df, settings=settings, call=fake)
    assert result.source == "llm"
    assert len(calls) == 1
    assert len(result.recommendations) == 2


def test_malformed_response_triggers_exactly_one_retry(df, settings):
    """Edge case 4.15: the retry budget is one, never an unbounded loop."""
    calls = []

    def fake(messages, **kwargs):
        calls.append(messages)
        return "not json at all"

    result = get_recommendations(UserPreferences(), df, settings=settings, call=fake)
    assert len(calls) == 2  # original + one corrective retry
    assert result.source == "fallback"


def test_corrective_retry_includes_the_error_detail(df, settings):
    seen = []

    def fake(messages, **kwargs):
        seen.append(messages)
        return "garbage"

    get_recommendations(UserPreferences(), df, settings=settings, call=fake)
    retry_messages = seen[1]
    assert retry_messages[-1]["role"] == "user"
    assert "JSON" in retry_messages[-1]["content"]
    assert retry_messages[-2]["role"] == "assistant"


def test_retry_that_succeeds_yields_llm_results(df, settings):
    from src.engine.filtering import filter_candidates

    candidates, _ = filter_candidates(df, UserPreferences())
    responses = ["```\nbroken\n```", reply(candidates, 1)]

    def fake(messages, **kwargs):
        return responses.pop(0)

    result = get_recommendations(UserPreferences(), df, settings=settings, call=fake)
    assert result.source == "llm"
    assert len(result.recommendations) == 1


@pytest.mark.parametrize(
    "error",
    [
        LLMUnavailableError("retries exhausted"),
        AuthenticationFailedError("bad key"),
        EmptyResponseError("token exhaustion"),
    ],
)
def test_llm_failures_degrade_to_fallback(df, settings, error):
    """Edge case 4.6: no exception escapes to the caller."""

    def fake(messages, **kwargs):
        raise error

    result = get_recommendations(UserPreferences(), df, settings=settings, call=fake)
    assert result.source == "fallback"
    assert len(result.recommendations) == 5


def test_a_retired_model_id_is_raised_not_hidden(df, settings):
    """Edge case 4.7a: a dead id must not look like a permanent outage."""

    def fake(messages, **kwargs):
        raise ModelNotFoundError("model gone")

    with pytest.raises(ModelNotFoundError):
        get_recommendations(UserPreferences(), df, settings=settings, call=fake)


def test_empty_candidate_set_short_circuits_before_the_llm(df, settings):
    """No call is made, and prompt building is never asked to rank nothing."""
    called = []

    def fake(messages, **kwargs):
        called.append(1)
        return "{}"

    low_only = df[(df["location"] == "Basavanagudi") & (df["budget_tier"] == "low")]
    prefs = UserPreferences(location="Basavanagudi", budget="high", cuisine="Italian")
    result = get_recommendations(prefs, low_only, settings=settings, call=fake)
    assert called == []
    assert result.recommendations == []
    assert result.source == "fallback"
    assert result.relaxations


def test_relaxations_survive_into_the_result(df, settings):
    from src.engine.filtering import filter_candidates

    prefs = UserPreferences(location="Basavanagudi", budget="high")
    expected, relaxations = filter_candidates(df, prefs)

    def fake(messages, **kwargs):
        return reply(expected, 1)

    result = get_recommendations(prefs, df, settings=settings, call=fake)
    assert result.relaxations == relaxations
    assert result.relaxations
