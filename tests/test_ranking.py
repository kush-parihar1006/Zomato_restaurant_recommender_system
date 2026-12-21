"""Bayesian scorer (architecture §7.5). Phase 4 extends this file."""

import pandas as pd
import pytest

from src.engine.ranking import bayesian_score, dataset_mean_rating
from tests.fixtures.restaurants import sample_restaurants


def _frame(rows):
    return pd.DataFrame(rows)


def test_high_votes_outrank_a_thinly_voted_perfect_score():
    """The whole point of smoothing: 5.0 from 3 votes is weaker evidence."""
    df = _frame(
        [
            {"name": "Thin", "rating": 5.0, "votes": 3},
            {"name": "Solid", "rating": 4.5, "votes": 4000},
        ]
    )
    scores = bayesian_score(df, mean_rating=4.0, vote_prior=100)
    assert scores.iloc[1] > scores.iloc[0]


def test_unrated_restaurant_scores_exactly_the_dataset_mean():
    """No rating means no evidence, so the score is all prior."""
    df = _frame([{"name": "New", "rating": float("nan"), "votes": 0}])
    assert bayesian_score(df, mean_rating=4.2, vote_prior=100).iloc[0] == pytest.approx(4.2)


def test_score_approaches_raw_rating_as_votes_grow():
    df = _frame([{"name": "Famous", "rating": 4.8, "votes": 1_000_000}])
    assert bayesian_score(df, mean_rating=3.0, vote_prior=100).iloc[0] == pytest.approx(
        4.8, abs=0.01
    )


def test_zero_vote_prior_is_rejected():
    """vote_prior=0 with votes=0 would divide by zero and return NaN silently."""
    df = _frame([{"name": "X", "rating": 4.0, "votes": 0}])
    with pytest.raises(ValueError, match="vote_prior"):
        bayesian_score(df, mean_rating=4.0, vote_prior=0)


def test_dataset_mean_skips_unrated_rows_rather_than_counting_them_as_zero():
    df = _frame(
        [
            {"rating": 4.0, "votes": 10},
            {"rating": 5.0, "votes": 10},
            {"rating": float("nan"), "votes": 0},
        ]
    )
    assert dataset_mean_rating(df) == pytest.approx(4.5)


def test_dataset_mean_of_an_entirely_unrated_frame_is_zero_not_nan():
    """A NaN mean would poison every score downstream."""
    df = _frame([{"rating": float("nan"), "votes": 0}])
    assert dataset_mean_rating(df) == 0.0


def test_fixture_mean_is_in_a_sane_range():
    assert 3.5 < dataset_mean_rating(sample_restaurants()) < 4.6
