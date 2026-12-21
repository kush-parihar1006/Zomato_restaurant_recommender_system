"""Filtering engine (architecture §7.1), grouped by the Phase 2 edge cases."""

import pandas as pd
import pytest

from src.config import RATING_FLOOR
from src.engine.filtering import (
    filter_candidates,
    location_vocabulary,
    match_budget,
    match_cuisine,
    match_extras,
    match_location,
    match_rating,
    rank_candidates,
    relaxation_ladder,
    resolve_location,
)
from src.models import UserPreferences
from tests.fixtures.restaurants import sample_restaurants


@pytest.fixture
def df():
    return sample_restaurants()


def names(frame: pd.DataFrame) -> list[str]:
    return frame["name"].tolist()


def notes_of(frame_and_notes) -> list[str]:
    return frame_and_notes[1]


# ---------------------------------------------------------------------------
# Location resolution -- edge cases 2.2 to 2.5, plus block-level expansion
# ---------------------------------------------------------------------------


def test_exact_match_is_case_insensitive(df):
    """Edge case 2.3: case-insensitivity is the first check, not a fuzzy side effect."""
    vocab = location_vocabulary(df)
    for query in ("Indiranagar", "indiranagar", "INDIRANAGAR", "  Indiranagar  "):
        match = resolve_location(vocab, query)
        assert match.matched == ("Indiranagar",)
        assert match.fuzzy is False


def test_bare_neighbourhood_expands_to_its_blocks(df):
    """`location` is block-level: "Koramangala" must mean all nine rows, not one.

    Without prefix expansion this returns only the bare value and the
    architecture's own worked example misses every block.
    """
    match = resolve_location(location_vocabulary(df), "Koramangala")
    assert match.fuzzy is False
    assert "Koramangala" in match.matched
    assert "Koramangala 5th Block" in match.matched
    assert len(match.matched) == 8  # the bare value plus all seven fixture blocks


def test_a_specific_block_does_not_expand_to_its_siblings(df):
    """Expansion runs one way only: asking for 5th Block must not return 6th."""
    match = resolve_location(location_vocabulary(df), "Koramangala 5th Block")
    assert match.matched == ("Koramangala 5th Block",)


def test_expansion_only_breaks_on_whole_words(df):
    """"Koraman" is a character prefix but not a word prefix -- it must not match."""
    assert resolve_location(location_vocabulary(df), "Koraman").resolved is False


def test_typo_resolves_via_fuzzy_match(df):
    """Edge case 2.2: architecture §7.1 names this exact example."""
    match = resolve_location(location_vocabulary(df), "Koramangla")
    assert match.fuzzy is True
    assert "Koramangala" in match.matched


def test_fuzzy_hit_on_a_bare_name_still_expands_to_blocks(df):
    """A misspelling must not silently narrow the search to the bare value."""
    assert len(resolve_location(location_vocabulary(df), "Koramangla").matched) == 8


@pytest.mark.parametrize("query", ["jaynagar", "whitefeild", "indiranagr"])
def test_realistic_typos_clear_the_threshold(df, query):
    assert resolve_location(location_vocabulary(df), query).resolved is True


@pytest.mark.parametrize("query", ["Mumbai", "Delhi", "New York", "xyzzy123", ""])
def test_non_bangalore_and_gibberish_do_not_resolve(df, query):
    """Edge cases 2.4 and 2.5.

    "New York" is the regression that matters: it scores 85.5 against
    "New BEL Road" under `fuzz.WRatio`, clearing the default threshold of 85 and
    silently resolving a different country to a Bangalore neighbourhood. The
    engine uses `fuzz.ratio` precisely so this returns unresolved.
    """
    assert resolve_location(location_vocabulary(df), query).resolved is False


def test_unresolved_location_is_distinguishable_from_a_zero_match(df):
    """Phase 5 needs "wrong city" and "right city, no matches" to differ (2.4)."""
    unresolved = resolve_location(location_vocabulary(df), "Mumbai")
    real = resolve_location(location_vocabulary(df), "Whitefield")
    assert unresolved.resolved is False
    assert real.resolved is True and match_location(df, "Whitefield").sum() == 2


def test_match_location_is_all_false_when_nothing_resolves(df):
    assert match_location(df, "Mumbai").any() == False  # noqa: E712
    assert match_location(df, None).all() == True  # noqa: E712


def test_label_reports_the_broadest_matched_neighbourhood(df):
    assert resolve_location(location_vocabulary(df), "Koramangla").label == "Koramangala"


# ---------------------------------------------------------------------------
# Cuisine -- edge cases 2.6 to 2.8
# ---------------------------------------------------------------------------


def test_cuisine_match_is_case_insensitive(df):
    """Edge case 2.6."""
    assert match_cuisine(df, "chinese").sum() == match_cuisine(df, "Chinese").sum() == 2


def test_compound_cuisine_does_not_match_separate_tokens(df):
    """Edge case 2.7 -- the exact bug list-membership matching exists to prevent.

    Curry Leaf lists "North Indian" and "Chinese" as separate cuisines. A
    substring match on joined text would wrongly call that "Indo-Chinese".
    """
    assert match_cuisine(df, "Indo-Chinese").any() == False  # noqa: E712
    assert "Curry Leaf" in names(df[match_cuisine(df, "Chinese")])


def test_cuisine_is_not_a_substring_match(df):
    """"Indian" must not match via "South Indian" sharing a word, either."""
    matched = names(df[match_cuisine(df, "Indian")])
    assert matched == []


def test_unknown_cuisine_matches_nothing_without_raising(df):
    assert match_cuisine(df, "Ethiopian").any() == False  # noqa: E712


def test_empty_cuisine_is_a_no_op(df):
    assert match_cuisine(df, None).all() == True  # noqa: E712
    assert match_cuisine(df, "   ").all() == True  # noqa: E712


# ---------------------------------------------------------------------------
# Budget and rating -- edge cases 2.10, 2.11
# ---------------------------------------------------------------------------


def test_budget_match_excludes_unpriced_restaurants(df):
    """An unpriced row has no tier and must never be counted into one."""
    for tier in ("low", "medium", "high"):
        assert "Shiro Lounge" not in names(df[match_budget(df, (tier,))])


def test_budget_match_accepts_multiple_tiers(df):
    both = df[match_budget(df, ("low", "medium"))]
    assert set(both["budget_tier"]) == {"low", "medium"}


def test_no_rating_floor_keeps_unrated_restaurants(df):
    """Edge case 2.11, decided deliberately.

    `NaN >= 0.0` is False in pandas, so a naive comparison would drop every new
    restaurant even though the user asked for no floor at all. min_rating=0
    therefore skips the filter outright.
    """
    assert "New Leaf Bistro" in names(df[match_rating(df, 0.0)])
    assert len(df[match_rating(df, 0.0)]) == len(df)


def test_any_real_rating_floor_excludes_unrated_restaurants(df):
    """An unknown rating cannot be shown to clear a bar the user set."""
    assert "New Leaf Bistro" not in names(df[match_rating(df, 3.0)])


def test_rating_floor_is_inclusive(df):
    assert "Olive & Vine" in names(df[match_rating(df, 4.0)])


# ---------------------------------------------------------------------------
# Extras -- edge cases 2.12, 2.13
# ---------------------------------------------------------------------------


def test_extras_use_or_not_and(df):
    """Edge case 2.12: two near-exclusive tags must not require both."""
    both = df[match_extras(df, ("family-friendly", "quick service"))]
    assert "Tuscan Table" in names(both)  # family-friendly only
    assert "Dosa Point" in names(both)  # quick service only
    assert "Udupi Sagar" in names(both)  # both


def test_unknown_extra_matches_nothing_without_raising(df):
    """Edge case 2.13: free-text extras are a defense-in-depth boundary."""
    assert match_extras(df, ("vegan",)).any() == False  # noqa: E712


def test_extras_are_case_insensitive(df):
    assert match_extras(df, ("FAMILY-FRIENDLY",)).sum() == match_extras(
        df, ("family-friendly",)
    ).sum()


def test_empty_extras_are_a_no_op(df):
    assert match_extras(df, ()).all() == True  # noqa: E712


# ---------------------------------------------------------------------------
# The relaxation ladder -- order, rating floor, labels
# ---------------------------------------------------------------------------


def test_ladder_follows_the_documented_order():
    """Architecture §7.1: extras, budget, rating, location, cuisine."""
    prefs = UserPreferences(
        location="Indiranagar",
        budget="high",
        cuisine="Italian",
        min_rating=4.0,
        extras=["cafe"],
    )
    notes = [note for note, _ in relaxation_ladder(prefs) if note is not None]
    assert notes == [
        "ignored your extras (cafe)",
        "widened budget to medium|high",
        "lowered the minimum rating to 3.5",
        "lowered the minimum rating to 3.0",
        "widened the search beyond Indiranagar to all of Bangalore",
        "dropped the Italian cuisine filter",
    ]


def test_rating_relaxation_stops_at_the_floor():
    """Edge case 2.10: 0.5 steps that actually reach 3.0 and stop there."""
    prefs = UserPreferences(min_rating=4.8)
    states = [state for _, state in relaxation_ladder(prefs)]
    ratings = [state.min_rating for state in states]
    assert ratings == [4.8, 4.3, 3.8, 3.3, RATING_FLOOR]
    assert min(ratings) == RATING_FLOOR


def test_ladder_skips_rungs_for_constraints_that_were_never_set():
    """An all-default query has nothing to give up."""
    notes = [note for note, _ in relaxation_ladder(UserPreferences()) if note is not None]
    assert notes == []


def test_high_budget_widens_downward():
    """Edge case 2.9: `high` has no tier above it, so adjacency must go both ways."""
    prefs = UserPreferences(budget="high")
    notes = [note for note, _ in relaxation_ladder(prefs) if note is not None]
    assert notes == ["widened budget to medium|high"]


# ---------------------------------------------------------------------------
# filter_candidates -- end to end
# ---------------------------------------------------------------------------


def test_no_preferences_returns_the_capped_dataset_unrelaxed(df):
    """Edge cases 2.1 and 2.16: "no preference" is not "no match"."""
    candidates, relaxations = filter_candidates(df, UserPreferences(), max_candidates=20)
    assert len(candidates) == 20
    assert relaxations == []


def test_cap_and_ladder_are_independent(df):
    """Edge case 2.16: relaxation fires on too few, never on too many."""
    candidates, relaxations = filter_candidates(
        df, UserPreferences(), max_candidates=3, min_candidates=5
    )
    assert len(candidates) == 3
    assert relaxations == []


def test_candidates_are_ordered_by_bayesian_score(df):
    candidates, _ = filter_candidates(df, UserPreferences(), max_candidates=5)
    assert names(candidates)[0] == "Toit"  # 4.7 from 6,200 votes
    assert "Pizza Verde" not in names(candidates)  # 3.6 from 150


def test_identical_queries_return_identical_shortlists(df):
    """Edge case 2.17: non-determinism would make the LLM look inconsistent."""
    prefs = UserPreferences(location="Koramangala")
    first, _ = filter_candidates(df, prefs)
    second, _ = filter_candidates(df, prefs)
    assert names(first) == names(second)


def test_exact_score_ties_break_deterministically_on_name(df):
    """Dosa Point and Chaat Corner hold identical rating and votes by design."""
    tied = df[df["name"].isin(["Dosa Point", "Chaat Corner"])]
    ordered = rank_candidates(tied, mean_rating=4.2)
    assert names(ordered) == ["Chaat Corner", "Dosa Point"]


def test_budget_relaxes_before_location(df):
    """Edge case 2.9 end to end: Basavanagudi holds no high-tier restaurant."""
    prefs = UserPreferences(location="Basavanagudi", budget="high")
    _, relaxations = filter_candidates(df, prefs)
    assert relaxations == [
        "widened budget to medium|high",
        "widened the search beyond Basavanagudi to all of Bangalore",
    ]


def test_block_expansion_changes_the_architectures_worked_query(df):
    """"Koramangala, medium, Italian, 4.0" -- architecture §7.2's own example.

    Exact matching alone finds only the bare-valued Olive & Vine; expansion also
    reaches Tuscan Table in 5th Block, which is the better answer.
    """
    prefs = UserPreferences(
        location="Koramangala", budget="medium", cuisine="Italian", min_rating=4.0
    )
    candidates, relaxations = filter_candidates(df, prefs, min_candidates=2)
    assert set(names(candidates)) == {"Tuscan Table", "Olive & Vine"}
    assert relaxations == []


def test_cuisine_absent_everywhere_exhausts_the_ladder(df):
    """Edge case 2.8: cuisine is dropped last, and only once all else has failed."""
    prefs = UserPreferences(location="Indiranagar", cuisine="Ethiopian")
    candidates, relaxations = filter_candidates(df, prefs)
    assert relaxations == [
        "widened the search beyond Indiranagar to all of Bangalore",
        "dropped the Ethiopian cuisine filter",
    ]
    assert len(candidates) > 0


def test_unresolvable_location_still_returns_results_via_the_ladder(df):
    """The engine does not dead-end on "Mumbai" -- but Phase 5 should intercept.

    `resolve_location` is public precisely so the UI can show the Bangalore-only
    scope message before this path is ever reached (edge case 2.4).
    """
    candidates, relaxations = filter_candidates(df, UserPreferences(location="Mumbai"))
    assert len(candidates) > 0
    assert "widened the search beyond Mumbai to all of Bangalore" in relaxations


def test_sparse_result_returns_fewer_than_the_floor(df):
    """Edge case 2.14: the floor is a target, not a guarantee."""
    basavanagudi = df[df["location"] == "Basavanagudi"]
    candidates, relaxations = filter_candidates(
        basavanagudi, UserPreferences(budget="high"), min_candidates=5
    )
    assert names(candidates) == ["Mavalli Rooms"]
    assert relaxations[0] == "widened budget to medium|high"


def test_zero_matches_after_full_relaxation_returns_empty_not_an_exception(df):
    """Edge case 2.15 -- the one combination that must route to the empty state."""
    low_only = df[(df["location"] == "Basavanagudi") & (df["budget_tier"] == "low")]
    prefs = UserPreferences(
        location="Basavanagudi",
        budget="high",
        cuisine="Italian",
        min_rating=4.5,
        extras=["cafe"],
    )
    candidates, relaxations = filter_candidates(low_only, prefs)
    assert candidates.empty
    assert relaxations == [
        "ignored your extras (cafe)",
        "widened budget to medium|high",
        "lowered the minimum rating to 4.0",
        "lowered the minimum rating to 3.5",
        "lowered the minimum rating to 3.0",
        "widened the search beyond Basavanagudi to all of Bangalore",
        "dropped the Italian cuisine filter",
    ]


def test_empty_input_frame_is_handled(df):
    candidates, _ = filter_candidates(df.iloc[0:0], UserPreferences())
    assert candidates.empty


def test_returned_frame_keeps_the_serving_schema_and_a_clean_index(df):
    """Phase 3 serializes these columns; Phase 4 re-joins address and location."""
    candidates, _ = filter_candidates(df, UserPreferences(location="Indiranagar"))
    assert list(candidates.columns) == list(df.columns)
    assert list(candidates.index) == list(range(len(candidates)))
    assert "score" not in candidates.columns


def test_filtering_does_not_mutate_the_input_frame(df):
    before = df.copy(deep=True)
    filter_candidates(df, UserPreferences(location="Koramangala", budget="medium"))
    pd.testing.assert_frame_equal(df, before)
