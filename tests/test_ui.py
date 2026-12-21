"""Presentation helpers and the keyless pipeline path (Phase 5).

Phase 5's own exit criteria are a manual run-through, because a form and a set
of cards are what a human has to look at. What *is* unit-testable is everything
`presentation.py` holds -- the value-to-string mapping where the NaN-leak and
markdown-injection bugs live -- plus the no-API-key path, which the UI relies on
but a manual check can only confirm one environment at a time.

Imports no Streamlit: `presentation.py` is deliberately free of it.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from src.config import Settings, get_settings, try_get_settings
from src.engine.pipeline import get_recommendations
from src.models import RecommendationResult, UserPreferences
from src.models import EnrichedRecommendation
from src.ui.presentation import (
    ANY_BUDGET,
    card_html,
    escape_html,
    header_html,
    results_head_html,
    budget_choices,
    cost_label,
    cuisine_vocabulary,
    empty_state_message,
    escape_markdown,
    rating_label,
    relaxation_lines,
    scope_message,
    tag_vocabulary,
    tier_label,
)
from src.ui.theme import TAG_COLOURS
from tests.fixtures.restaurants import sample_restaurants


# --------------------------------------------------------------------------
# NaN must never reach the page (edge cases 5.8, 5.9)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_unrated_restaurant_is_not_rendered_as_a_zero(missing):
    """`0.0` would read as a real, terrible rating rather than "unknown"."""
    label = rating_label(missing, votes=0)
    assert label == "Not yet rated"
    assert "nan" not in label.lower()
    assert "0" not in label


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_unknown_cost_is_not_rendered_as_nan(missing):
    assert cost_label(missing) == "Cost not available"


def test_rating_label_reports_vote_counts():
    assert rating_label(4.5, 1203) == "4.5 ★ (1,203 votes)"
    assert rating_label(4.5, 1) == "4.5 ★ (1 vote)"
    # A rating with no votes behind it is weak evidence; saying so beats
    # implying 4.1 is as solid as a 4.1 from four thousand votes.
    assert rating_label(4.1, 0) == "4.1 ★ (no votes yet)"


def test_unpriced_restaurant_claims_no_tier():
    assert tier_label(None) == "budget unknown"
    assert tier_label("medium") == "medium budget"


# --------------------------------------------------------------------------
# Markdown escaping (cross-cutting case X.3)
# --------------------------------------------------------------------------


def test_names_that_are_markdown_syntax_are_escaped():
    """Real names from the ingested data, not hypotheticals."""
    assert escape_markdown("#refuel").startswith("\\#")
    assert "\\`" in escape_markdown("Pathumma`s Kitchen")


def test_prose_is_left_readable():
    """Escaping `.` or `-` would put visible backslashes through every card."""
    prose = "Serves Italian; in the medium price tier - rated 4.5 from 1,203 votes."
    assert escape_markdown(prose) == prose


def test_dollar_amounts_cannot_become_latex():
    """Streamlit renders `$...$` as maths, which silently eats the text."""
    assert escape_markdown("$10 to $20") == "\\$10 to \\$20"


def test_every_displayed_string_survives_a_maximally_sparse_row():
    """Cross-cutting case X.1 reaching the view layer rather than the engine."""
    assert rating_label(float("nan"), 0) == "Not yet rated"
    assert cost_label(float("nan")) == "Cost not available"
    assert tier_label(None) == "budget unknown"
    assert escape_markdown("") == ""


# --------------------------------------------------------------------------
# Vocabularies come from the data (edge case 5.2)
# --------------------------------------------------------------------------


def test_vocabularies_are_derived_from_the_frame():
    df = sample_restaurants()
    cuisines = cuisine_vocabulary(df)
    assert "Italian" in cuisines
    assert cuisines == sorted(set(cuisines)), "deduplicated and ordered"
    assert set(tag_vocabulary(df)) <= {
        "family-friendly",
        "quick service",
        "fine dining",
        "cafe",
        "highly rated",
        "party",
    }


def test_vocabularies_tolerate_empty_list_columns():
    """X.1's sparse row has no cuisines at all and must not break the form."""
    df = pd.DataFrame([{"cuisines": [], "tags": []}, {"cuisines": None, "tags": None}])
    assert cuisine_vocabulary(df) == []
    assert tag_vocabulary(df) == []


def test_budget_labels_quote_the_ingested_cut_points():
    """Hardcoded bands would drift from the percentiles actually used (§5.5)."""
    labels = budget_choices({"low_max": 300.0, "medium_max": 500.0})
    assert labels[ANY_BUDGET] is None
    assert set(labels.values()) == {None, "low", "medium", "high"}
    assert any("300" in label for label in labels)


def test_budget_labels_degrade_without_metadata():
    """A Parquet file written without cuts must not invent rupee bands."""
    labels = budget_choices({})
    assert set(labels.values()) == {None, "low", "medium", "high"}
    assert not any("₹" in label for label in labels)


# --------------------------------------------------------------------------
# Scope and empty states (architecture §1.1, §9)
# --------------------------------------------------------------------------


def test_scope_message_names_bangalore_and_the_query():
    message = scope_message("  Delhi  ")
    assert "Delhi" in message
    assert "Bangalore" in message


def test_empty_state_names_the_rating_floor_when_a_rating_was_set():
    """After a full ladder run only the rating floor and budget still bind."""
    message = empty_state_message(UserPreferences(min_rating=4.5, cuisine="Sushi"))
    assert "3.0" in message
    # Naming the cuisine would send the user to change a filter the ladder has
    # already dropped entirely.
    assert "Sushi" not in message


def test_empty_state_falls_through_to_budget():
    message = empty_state_message(UserPreferences(budget="high"))
    assert "high" in message


def test_empty_state_handles_a_query_with_nothing_to_relax():
    message = empty_state_message(UserPreferences())
    assert "ingest" in message


def test_relaxation_lines_are_bulleted_and_escaped():
    result = RecommendationResult(
        summary="s",
        recommendations=[],
        relaxations=["widened budget to medium|high", "dropped the Italian cuisine filter"],
    )
    assert relaxation_lines(result) == [
        "- widened budget to medium|high",
        "- dropped the Italian cuisine filter",
    ]


# --------------------------------------------------------------------------
# No API key (Phase 5 exit criterion: "disabling the API key still produces a
# usable, labelled result")
# --------------------------------------------------------------------------


@pytest.fixture
def no_env_file(monkeypatch):
    """A machine with neither GROQ_API_KEY nor a .env to read it from."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_try_get_settings_returns_none_when_only_the_key_is_missing(no_env_file):
    assert try_get_settings() is None


def test_try_get_settings_reraises_any_other_misconfiguration(monkeypatch, no_env_file):
    """A bad MAX_TOKENS must not be laundered into "no key, use the fallback"."""
    monkeypatch.setenv("GROQ_API_KEY", "a-real-looking-key")
    monkeypatch.setenv("MAX_TOKENS", "not-a-number")
    get_settings.cache_clear()
    with pytest.raises(ValidationError):
        try_get_settings()


def test_pipeline_without_a_key_returns_labelled_fallback_results(
    no_env_file, monkeypatch
):
    """The LLM is never called, and the result says so."""

    def fail(*args, **kwargs):  # pragma: no cover - must not run
        raise AssertionError("no client may be built without a key")

    # If the keyless stub works, nothing ever reaches the provider SDK.
    monkeypatch.setattr("src.engine.llm.build_client", fail)

    result = get_recommendations(
        UserPreferences(location="Koramangala", min_rating=4.0),
        sample_restaurants(),
    )
    assert result.source == "fallback"
    assert result.recommendations
    assert "not written by an AI" in result.summary


def test_an_explicit_test_double_is_never_replaced_by_the_keyless_stub(no_env_file):
    """Injecting `call` must still work on a machine with no key configured."""
    payload = (
        '{"summary": "Two good options.", "recommendations": ['
        '{"id": 0, "name": "%s", "cuisine": "Italian", "rating": 4.0,'
        ' "cost_for_two": 800, "explanation": "Wood-fired pizza nearby."}]}'
    )
    candidates = sample_restaurants()
    name = candidates.iloc[0]["name"]

    result = get_recommendations(
        UserPreferences(),
        candidates,
        settings=Settings(groq_api_key="injected"),
        call=lambda messages, settings=None: payload % name,
    )
    assert result.source == "llm"


# --------------------------------------------------------------------------
# HTML card rendering (the Stitch design)
#
# The cards moved from markdown to HTML, which moves the injection risk with
# them: markdown escaping is no defence inside an HTML attribute.
# --------------------------------------------------------------------------


def _recommendation(**overrides) -> EnrichedRecommendation:
    fields = dict(
        id=0,
        name="Toit",
        cuisine="Continental, Finger Food",
        rating=4.7,
        cost_for_two=1500.0,
        explanation="A brick-walled staple with house-brewed wheat beers.",
        address="298, 100 Feet Road, Indiranagar",
        location="Indiranagar",
        service_types=["Dine-out"],
        votes=14210,
        budget_tier="high",
        tags=["party", "highly rated"],
    )
    fields.update(overrides)
    return EnrichedRecommendation(**fields)


def test_html_escaping_closes_the_attribute_hole():
    """`quote=True`: a name with a quote would otherwise escape its attribute."""
    assert escape_html('Pathumma\'s Kitchen') == "Pathumma&#x27;s Kitchen"
    assert escape_html("<script>alert(1)</script>") == (
        "&lt;script&gt;alert(1)&lt;/script&gt;"
    )


def test_card_renders_every_field_the_design_shows():
    html = card_html(1, _recommendation())
    for fragment in (
        "1. Toit",
        "Continental, Finger Food · Indiranagar",
        "4.7 ★",
        "(14,210 votes)",
        "₹1,500 for two",
        "high budget",
        "house-brewed wheat beers",
        "Address and service options",
        "298, 100 Feet Road, Indiranagar",
    ):
        assert fragment in html, fragment


def test_card_markup_cannot_be_broken_by_restaurant_data():
    """A name carrying HTML must render as text, not as markup."""
    html = card_html(1, _recommendation(name='Bar "Quote" <b>Bold</b>'))
    assert "<b>Bold</b>" not in html
    assert "&lt;b&gt;Bold&lt;/b&gt;" in html


def test_card_tags_carry_the_attribute_the_stylesheet_matches():
    """`data-tag` is the hook the per-tag pastel colours key off."""
    html = card_html(1, _recommendation(tags=["party"]))
    assert 'data-tag="party"' in html


def test_every_tag_in_the_vocabulary_has_a_colour():
    """A seventh tag added upstream would otherwise render as plain grey."""
    expected = {
        "family-friendly",
        "quick service",
        "fine dining",
        "cafe",
        "party",
        "highly rated",
    }
    assert set(TAG_COLOURS) == expected
    assert len(set(TAG_COLOURS.values())) == len(expected), "each tag a distinct hue"


def test_card_states_missing_rating_and_cost_in_words():
    """Edge cases 5.8 and 5.9 survive the move to HTML."""
    html = card_html(1, _recommendation(rating=None, cost_for_two=None, votes=0))
    assert "Not yet rated" in html
    assert "Cost not available" in html
    assert "nan" not in html.lower()
    assert "votes)" not in html, "no empty vote parenthetical when unrated"


def test_results_head_is_singular_for_one_card():
    assert "1 recommendation<" in results_head_html(1, "One good option.")
    assert "2 recommendations" in results_head_html(2, "Two good options.")


def test_results_head_escapes_the_model_written_summary():
    assert "&lt;b&gt;" in results_head_html(1, "A <b>bold</b> pick.")


def test_header_counts_are_thousands_separated():
    assert "12,453 restaurants across 93 neighbourhoods" in header_html(12453, 93)
