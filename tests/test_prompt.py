"""Prompt construction (architecture §7.2), grouped by the Phase 3 edge cases."""

import json

import pandas as pd
import pytest

from src.engine.filtering import filter_candidates
from src.engine.prompt import (
    CANDIDATE_FIELDS,
    SYSTEM_PROMPT,
    EmptyCandidateSetError,
    build_messages,
    build_user_message,
    estimate_tokens,
    serialize_candidates,
)
from src.models import UserPreferences
from tests.fixtures.restaurants import sample_restaurants


@pytest.fixture
def df():
    return sample_restaurants()


@pytest.fixture
def shortlist(df):
    candidates, _ = filter_candidates(df, UserPreferences(location="Koramangala"))
    return candidates


def user_content(messages):
    return next(m["content"] for m in messages if m["role"] == "user")


def candidate_json(messages):
    body = user_content(messages).split("Candidates (JSON):\n", 1)[1]
    return json.loads(body.split("\n\n", 1)[0])


# ---------------------------------------------------------------------------
# Message shape
# ---------------------------------------------------------------------------


def test_messages_are_openai_groq_shaped(shortlist):
    messages = build_messages(shortlist, UserPreferences())
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert all(isinstance(m["content"], str) for m in messages)


def test_system_prompt_states_every_rule_from_the_architecture(shortlist):
    """These rules are the only thing standing between the model and invention."""
    for fragment in (
        "ONLY restaurants from the provided candidate list",
        "Never invent",
        "not by rating alone",
        "votes` as confidence",
        "say so plainly",
        "shortlist was filtered",
        "stated explicitly above the candidate",
        "specific to THIS restaurant",
        "valid JSON only",
    ):
        assert fragment in SYSTEM_PROMPT


def test_output_schema_is_stated_in_the_prompt(shortlist):
    """Redundant with `response_format`, deliberately: it survives a model swap."""
    content = user_content(build_messages(shortlist, UserPreferences()))
    assert '"summary"' in content and '"recommendations"' in content
    assert '"explanation"' in content


# ---------------------------------------------------------------------------
# Candidate serialization -- field set and JSON safety
# ---------------------------------------------------------------------------


def test_serializer_emits_exactly_the_intended_fields(shortlist):
    """Regression guard against field leakage -- every extra field costs tokens."""
    for record in serialize_candidates(shortlist):
        assert tuple(record) == CANDIDATE_FIELDS


def test_location_reaches_the_prompt(shortlist):
    """The model cannot report on a location constraint it cannot see.

    Regression for a summary that called an all-Indiranagar shortlist proof the
    location filter had been relaxed, because no candidate carried a location.
    """
    content = user_content(build_messages(shortlist, UserPreferences()))
    assert '"location"' in content
    for location in shortlist["location"]:
        assert location in content


def test_address_and_service_types_never_reach_the_prompt(shortlist):
    """They inform display only, and are re-joined after parsing in Phase 4."""
    content = user_content(build_messages(shortlist, UserPreferences()))
    assert "address" not in content
    assert "service_types" not in content
    assert "Bengaluru" not in content  # the address suffix in the fixture


def test_empty_dish_liked_serializes_as_an_empty_list(df):
    """Edge case 3.1: "no known dishes" is information, not a missing field."""
    row = df[df["name"] == "New Leaf Bistro"]
    record = serialize_candidates(row)[0]
    assert record["dish_liked"] == []
    assert "dish_liked" in record


def test_unrated_restaurant_serializes_as_json_null_not_nan(df):
    """`json.dumps(float("nan"))` emits a bare NaN token, which is invalid JSON."""
    row = df[df["name"] == "New Leaf Bistro"]
    assert serialize_candidates(row)[0]["rating"] is None
    encoded = json.dumps(serialize_candidates(row))
    assert "NaN" not in encoded
    json.loads(encoded)  # must round-trip through a strict parser


def test_unpriced_restaurant_serializes_cost_and_tier_as_null(df):
    row = df[df["name"] == "Shiro Lounge"]
    record = serialize_candidates(row)[0]
    assert record["cost_for_two"] is None
    assert record["budget_tier"] is None


def test_apostrophes_in_names_are_escaped_by_the_json_encoder(df):
    """Edge case 3.2: 925 real names contain an apostrophe."""
    row = df[df["name"] == "Nonna's Kitchen"]
    messages = build_messages(row, UserPreferences())
    assert json.loads(json.dumps(candidate_json(messages)))[0]["name"] == "Nonna's Kitchen"


@pytest.mark.parametrize(
    "name", ['Quote " Cafe', "Back\\slash Diner", "Newline\nGrill", "Tab\tHouse"]
)
def test_characters_needing_escaping_survive_the_round_trip(df, name):
    row = df.head(1).copy()
    row.at[row.index[0], "name"] = name
    messages = build_messages(row, UserPreferences())
    assert candidate_json(messages)[0]["name"] == name


def test_non_ascii_names_pass_through_unescaped(df):
    """Edge case 3.3: the repaired "Café" must reach the model as itself."""
    row = df.head(1).copy()
    row.at[row.index[0], "name"] = "Café Down The Alley"
    row.at[row.index[0], "dish_liked"] = ["Crème Brûlée", "इडली"]
    messages = build_messages(row, UserPreferences())
    content = user_content(messages)
    assert "Café Down The Alley" in content  # literal, not \u00e9
    assert "\\u00e9" not in content
    record = candidate_json(messages)[0]
    assert record["name"] == "Café Down The Alley"
    assert record["dish_liked"] == ["Crème Brûlée", "इडली"]


def test_serialized_values_are_plain_python_types(shortlist):
    """numpy scalars break `json.dumps`; the serializer must unwrap them."""
    encoded = json.dumps(serialize_candidates(shortlist), ensure_ascii=False)
    assert isinstance(encoded, str)
    for record in serialize_candidates(shortlist):
        assert isinstance(record["votes"], int)
        assert record["rating"] is None or isinstance(record["rating"], float)


def test_whole_rupee_costs_drop_the_decimal(df):
    """450.0 wastes characters on every row of every request."""
    row = df[df["name"] == "Tuscan Table"]
    assert serialize_candidates(row)[0]["cost_for_two"] == 450


# ---------------------------------------------------------------------------
# Preferences and relaxations -- edge cases 3.6, 3.7
# ---------------------------------------------------------------------------


def test_no_relaxations_is_stated_in_words_not_by_omission(shortlist):
    """Silence let the model infer a relaxation that never happened.

    Edge case 3.6 was right that a bare "Relaxations applied: []" reads as a
    hint that something was given up, but omitting the line entirely left the
    answer to inference -- and a shortlist matching every stated preference was
    summarised as the product of a relaxed location filter.
    """
    content = build_user_message(shortlist, UserPreferences(), [])
    assert "Relaxations applied: none" in content
    assert "satisfies the stated preferences exactly" in content
    # The thing edge case 3.6 actually warned about must still not appear.
    assert "Relaxations applied: []" not in content


def test_relaxation_notes_appear_verbatim_when_present(shortlist):
    notes = ["widened budget to medium|high", "dropped the Italian cuisine filter"]
    content = build_user_message(shortlist, UserPreferences(), notes)
    assert "Relaxations applied" in content
    for note in notes:
        assert note in content


def test_only_stated_preferences_are_rendered(shortlist):
    """`location=None` would read as a constraint the model should comment on."""
    content = build_user_message(
        shortlist, UserPreferences(location="Koramangala"), []
    )
    assert "location=Koramangala" in content
    assert "None" not in content
    assert "budget=" not in content
    assert "min_rating=" not in content  # default 0.0 is "no floor", not a preference


def test_no_preferences_renders_an_explicit_none_stated(shortlist):
    assert "Preferences: none stated" in build_user_message(shortlist, UserPreferences(), [])


def test_freeform_cuisine_is_passed_through_verbatim(shortlist):
    """Edge case 3.7: interpreting nuance is the model's job, not the filter's."""
    phrase = "something spicy and Indian please"
    content = build_user_message(shortlist, UserPreferences(cuisine=phrase), [])
    assert f"cuisine={phrase}" in content


def test_extras_are_rendered_when_stated(shortlist):
    content = build_user_message(
        shortlist, UserPreferences(extras=["family-friendly"]), []
    )
    assert "family-friendly" in content.split("Candidates (JSON):")[0]


# ---------------------------------------------------------------------------
# Contract boundaries -- edge cases 3.4, 3.5
# ---------------------------------------------------------------------------


def test_empty_candidate_set_raises_rather_than_asking_for_nothing(df):
    """Edge case 3.4: a prompt to rank nothing invites invention."""
    with pytest.raises(EmptyCandidateSetError, match="at least one candidate"):
        build_messages(df.iloc[0:0], UserPreferences())


def test_single_candidate_asks_for_up_to_five_not_exactly_five(df):
    """Edge case 3.5: demanding 5 from a list of 1 invites four inventions."""
    messages = build_messages(df.head(1), UserPreferences())
    content = user_content(messages)
    assert "up to 5" in content
    assert len(candidate_json(messages)) == 1


# ---------------------------------------------------------------------------
# Token budget -- edge case 3.8
# ---------------------------------------------------------------------------


def test_full_shortlist_stays_within_budget(df):
    """The 20-candidate cap is what bounds prompt size, as designed."""
    candidates, relaxations = filter_candidates(df, UserPreferences())
    messages = build_messages(candidates, UserPreferences(), relaxations)
    assert estimate_tokens(messages) < 6000
    assert len(candidate_json(messages)) == len(candidates)


def test_over_budget_prompt_trims_from_the_weakest_end(shortlist):
    """Edge case 3.8: trim rather than send a prompt the API will truncate."""
    full = candidate_json(build_messages(shortlist, UserPreferences()))
    trimmed = candidate_json(build_messages(shortlist, UserPreferences(), max_prompt_tokens=400))
    assert 0 < len(trimmed) < len(full)
    # Phase 2 hands the frame over in score order, so the survivors are a
    # prefix of the original -- the strongest candidates, not an arbitrary cut.
    assert [r["name"] for r in trimmed] == [r["name"] for r in full][: len(trimmed)]


def test_trimming_never_empties_the_shortlist(shortlist):
    """One candidate is a usable prompt; zero is not."""
    messages = build_messages(shortlist, UserPreferences(), max_prompt_tokens=1)
    assert len(candidate_json(messages)) == 1


def test_a_pathological_row_cannot_blow_the_budget_for_its_whole_request(df):
    """A single bad Phase 1 row must not cost every request that includes it."""
    rows = df.head(6).copy()
    rows.at[rows.index[-1], "dish_liked"] = ["Very Long Dish Name " * 200]
    messages = build_messages(rows, UserPreferences(), max_prompt_tokens=3000)
    assert estimate_tokens(messages) <= 3000


def test_token_estimate_errs_high_against_the_measured_ratio():
    """A guard that under-counts is worse than no guard at all."""
    messages = [{"role": "user", "content": "x" * 6869}]
    # The real 6,869-character prompt billed 2,103 tokens.
    assert estimate_tokens(messages) > 2103
