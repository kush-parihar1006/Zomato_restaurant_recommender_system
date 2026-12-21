import pytest
from pydantic import ValidationError

from src.models import Recommendation, RecommendationResponse, UserPreferences


def test_preferences_default_to_fully_unconstrained():
    prefs = UserPreferences()

    assert prefs.location is None
    assert prefs.budget is None
    assert prefs.cuisine is None
    assert prefs.min_rating == 0.0
    assert prefs.extras == []


@pytest.mark.parametrize("bad_rating", [5.1, -1.0])
def test_min_rating_outside_zero_to_five_rejected(bad_rating):
    with pytest.raises(ValidationError):
        UserPreferences(min_rating=bad_rating)


@pytest.mark.parametrize("good_rating", [0.0, 5.0])
def test_min_rating_boundaries_accepted(good_rating):
    assert UserPreferences(min_rating=good_rating).min_rating == good_rating


def test_unknown_budget_tier_rejected():
    with pytest.raises(ValidationError):
        UserPreferences(budget="cheap")


def test_recommendation_requires_nonempty_explanation():
    with pytest.raises(ValidationError):
        Recommendation(
            name="Jalsa",
            cuisine="North Indian",
            rating=4.1,
            cost_for_two=800.0,
            explanation="",
        )


def test_response_rejects_empty_recommendation_list():
    with pytest.raises(ValidationError):
        RecommendationResponse(summary="nothing matched", recommendations=[])


def test_response_rejects_more_than_five_recommendations():
    one = Recommendation(
        name="Jalsa",
        cuisine="North Indian",
        rating=4.1,
        cost_for_two=800.0,
        explanation="Known for its lunch buffet.",
    )
    with pytest.raises(ValidationError):
        RecommendationResponse(summary="too many", recommendations=[one] * 6)
