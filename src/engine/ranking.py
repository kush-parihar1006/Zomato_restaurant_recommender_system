"""Bayesian-smoothed rating (architecture §7.5).

Phase 2 needs this only to order the candidate shortlist before truncating it
to ``MAX_CANDIDATES``. Phase 4 adds ``rank_deterministic()`` alongside it as the
no-LLM fallback path; the scorer itself is already the final version, so nothing
here has to move later.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DEFAULT_VOTE_PRIOR


def dataset_mean_rating(df: pd.DataFrame) -> float:
    """Mean rating ``C`` across rated restaurants only.

    Unrated rows are skipped rather than counted as zero -- including them would
    drag ``C`` down by the share of new restaurants, which is a property of
    Zomato's listing churn, not of Bangalore's food.
    """
    mean = pd.to_numeric(df["rating"], errors="coerce").mean()
    return 0.0 if pd.isna(mean) else float(mean)


def bayesian_score(
    df: pd.DataFrame,
    mean_rating: float,
    vote_prior: int = DEFAULT_VOTE_PRIOR,
) -> pd.Series:
    """``(v / (v + m)) * R + (m / (v + m)) * C`` per architecture §7.5.

    Shrinks a thinly-voted rating toward the dataset mean, so a 5.0 from three
    votes cannot outrank a 4.5 from four thousand.
    """
    if vote_prior <= 0:
        raise ValueError("vote_prior must be positive to keep the denominator non-zero")

    votes = pd.to_numeric(df["votes"], errors="coerce").fillna(0).astype("float64")
    rating = pd.to_numeric(df["rating"], errors="coerce").astype("float64")

    # An unrated restaurant scores exactly C: all prior, no evidence.
    rating = rating.fillna(mean_rating)

    weight = votes / (votes + vote_prior)
    score = weight * rating + (1.0 - weight) * mean_rating
    return pd.Series(np.asarray(score, dtype="float64"), index=df.index, name="score")


def _describe_match(row: pd.Series, prefs) -> str:
    """The part of the template that says *why* this restaurant is here."""
    reasons: list[str] = []
    if prefs.cuisine:
        matched = [
            c for c in row["cuisines"]
            if str(c).casefold() == str(prefs.cuisine).strip().casefold()
        ]
        if matched:
            reasons.append(f"serves {matched[0]}")
    if prefs.budget and row["budget_tier"] == prefs.budget:
        reasons.append(f"in the {prefs.budget} price tier")
    if prefs.location and row["location"]:
        reasons.append(f"in {row['location']}")
    if not reasons:
        cuisines = ", ".join(str(c) for c in row["cuisines"][:2])
        reasons.append(f"serves {cuisines}" if cuisines else "a Bangalore listing")
    sentence = "; ".join(reasons)
    # Not str.capitalize(): it lowercases the remainder, turning "Italian" into
    # "italian" and "Koramangala 5th Block" into "koramangala 5th block".
    return sentence[0].upper() + sentence[1:] if sentence else sentence


def _describe_rating(row: pd.Series) -> str:
    """Phrase an absent or thinly-evidenced rating without sounding broken.

    Edge case 4.18: "rated nan from 0 votes" reads as a data fault to a user,
    which undermines trust in exactly the mode that is already degraded.
    """
    rating, votes = row["rating"], int(row["votes"])
    if pd.isna(rating):
        return "newly listed, so its rating is not yet established"
    if votes == 0:
        return f"rated {rating:.1f}, though no votes have been recorded yet"
    if votes == 1:
        return f"rated {rating:.1f} from a single vote"
    return f"rated {rating:.1f} from {votes:,} votes"


def rank_deterministic(
    candidates: pd.DataFrame,
    prefs,
    mean_rating: float,
    vote_prior: int = DEFAULT_VOTE_PRIOR,
    limit: int = 5,
) -> tuple[str, list]:
    """Rank and explain without the LLM (architecture §7.5).

    Returns the same `(summary, recommendations)` shape as `parse_response`, so
    the pipeline can substitute one for the other. Explanations are templated
    and the caller labels the result as non-AI -- degrading to a clearly-marked
    weaker answer beats an error page, but passing a template off as a written
    explanation would be worse than either.
    """
    from src.models import EnrichedRecommendation

    if candidates.empty:
        return "No restaurants matched.", []

    scored = candidates.copy()
    scored["_score"] = bayesian_score(scored, mean_rating, vote_prior)
    ordered = scored.sort_values(
        by=["_score", "votes", "name"], ascending=[False, False, True], kind="mergesort"
    ).head(limit)

    picks = []
    for position, (_, row) in enumerate(ordered.iterrows()):
        cost = row["cost_for_two"]
        picks.append(
            EnrichedRecommendation(
                id=position,
                name=str(row["name"]),
                cuisine=", ".join(str(c) for c in row["cuisines"]) or "Unlisted",
                rating=None if pd.isna(row["rating"]) else float(row["rating"]),
                cost_for_two=None if pd.isna(cost) else float(cost),
                explanation=f"{_describe_match(row, prefs)}; {_describe_rating(row)}.",
                address=str(row["address"]),
                location=str(row["location"]),
                service_types=list(row["service_types"]),
                votes=int(row["votes"]),
                budget_tier=row["budget_tier"],
                tags=list(row["tags"]),
            )
        )

    summary = (
        f"Ranked {len(picks)} of {len(candidates)} matching restaurants by rating and "
        "review volume. These descriptions are generated from the dataset, not written "
        "by an AI assistant."
    )
    return summary, picks
