"""Candidate filtering and the relaxation ladder (architecture §7.1).

Pure pandas over the Phase 1 frame: no I/O, no network, no LLM, no global
state. Everything here is importable and testable without an API key.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import pandas as pd
from rapidfuzz import fuzz, process

from src.config import (
    BUDGET_TIERS,
    DEFAULT_FUZZY_THRESHOLD,
    DEFAULT_MAX_CANDIDATES,
    DEFAULT_MIN_CANDIDATES,
    DEFAULT_VOTE_PRIOR,
    RATING_FLOOR,
    RATING_RELAX_STEP,
)
from src.engine.ranking import bayesian_score, dataset_mean_rating
from src.models import UserPreferences

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Location resolution
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LocationMatch:
    """What a user's location string resolved to in the dataset vocabulary."""

    query: str
    matched: tuple[str, ...]
    fuzzy: bool

    @property
    def resolved(self) -> bool:
        return bool(self.matched)

    @property
    def label(self) -> str | None:
        """The neighbourhood name to show the user, or None if unresolved."""
        return min(self.matched, key=len) if self.matched else None


def location_vocabulary(df: pd.DataFrame) -> tuple[str, ...]:
    """Distinct, non-null neighbourhood names, sorted for determinism."""
    return tuple(sorted({str(v) for v in df["location"].dropna() if str(v).strip()}))


def resolve_location(
    locations, query: str, threshold: int = DEFAULT_FUZZY_THRESHOLD
) -> LocationMatch:
    """Resolve a free-text location to one or more dataset neighbourhoods.

    Three stages, in order:

    1. Case-insensitive exact match.
    2. **Prefix expansion.** ``location`` is block-level: the dataset holds a
       bare ``Koramangala`` *and* ``Koramangala 1st Block`` ... ``8th Block``.
       A user asking for "Koramangala" means all nine, so a query that is a
       whole-word prefix of a neighbourhood matches that neighbourhood too.
       Without this, the architecture's own worked example ("Koramangala,
       medium, Italian, 4.0") hits the bare value only and misses the blocks.
    3. ``rapidfuzz`` fallback above ``threshold``, for typos.

    Returns an unresolved match (``matched == ()``) when nothing clears the
    threshold. Phase 5 uses that to tell "wrong city" (architecture §1.1 scope
    message) apart from "right city, no matches" -- edge case 2.4 requires the
    two to produce different user-facing messages, so this distinction has to
    survive out of the filtering layer rather than collapsing into an empty
    DataFrame.
    """
    needle = (query or "").strip().casefold()
    if not needle:
        return LocationMatch(query=query, matched=(), fuzzy=False)

    vocab = {name: name.casefold() for name in locations}

    # Stages 1 and 2 share a pass: an exact hit and its block-level children
    # are equally "what the user asked for", not a relaxation of it.
    direct = tuple(
        name for name, folded in vocab.items() if _is_same_or_child(folded, needle)
    )
    if direct:
        return LocationMatch(query=query, matched=direct, fuzzy=False)

    resolved = _best_fuzzy_match(needle, vocab.values(), threshold)
    if resolved is None:
        log.info("Location %r did not resolve to any Bangalore neighbourhood", query)
        return LocationMatch(query=query, matched=(), fuzzy=True)

    # Expand the fuzzy hit too, so "Koramangla" reaches the blocks as well.
    hits = tuple(
        name for name, folded in vocab.items() if _is_same_or_child(folded, resolved)
    )
    return LocationMatch(query=query, matched=hits, fuzzy=True)


def _is_same_or_child(candidate: str, needle: str) -> bool:
    """True when `candidate` is `needle` or a whole-word extension of it."""
    return candidate == needle or candidate.startswith(needle + " ")


def _best_fuzzy_match(needle: str, folded_names, threshold: int) -> str | None:
    """Highest-scoring neighbourhood above `threshold`, ties broken for brevity.

    Uses ``fuzz.ratio`` rather than ``fuzz.WRatio``. WRatio blends in a partial
    ratio that scores a short query highly against any longer name containing
    something like it -- which is exactly what prefix expansion already handles
    above, and which also scores "New York" at 85.5 against "New BEL Road",
    clearing the default threshold of 85. That false positive is edge case 2.4
    verbatim: a non-Bangalore city silently resolving to a real neighbourhood.
    Plain ratio scores the same pair 50.0 while still clearing real typos
    (koramangla 95.2, indiranagr 95.2, jaynagar 94.1, whitefeild 90.0).
    """
    scored = process.extract(
        needle, list(folded_names), scorer=fuzz.ratio, score_cutoff=threshold, limit=None
    )
    if not scored:
        return None
    # Prefer the highest score, then the shortest name, then alphabetical, so
    # "koramangla" lands on bare "koramangala" rather than an arbitrary block
    # and identical queries always resolve identically (edge case 2.17).
    return min(scored, key=lambda item: (-item[1], len(item[0]), item[0]))[0]


# --------------------------------------------------------------------------
# Individual matchers -- each returns a boolean mask over `df`
# --------------------------------------------------------------------------


def _all_true(df: pd.DataFrame) -> pd.Series:
    return pd.Series(True, index=df.index, dtype=bool)


def match_location(
    df: pd.DataFrame, location: str | None, threshold: int = DEFAULT_FUZZY_THRESHOLD
) -> pd.Series:
    if not location:
        return _all_true(df)
    match = resolve_location(location_vocabulary(df), location, threshold)
    if not match.resolved:
        return pd.Series(False, index=df.index, dtype=bool)
    wanted = {name.casefold() for name in match.matched}
    folded = df["location"].map(lambda v: "" if pd.isna(v) else str(v).casefold())
    return folded.isin(wanted).astype(bool)


def match_cuisine(df: pd.DataFrame, cuisine: str | None) -> pd.Series:
    """Case-insensitive membership in the `cuisines` list.

    Deliberately **not** a substring match on joined text (architecture §5.2
    hazard 4): "Indo-Chinese" must not match a restaurant listing "Indian" and
    "Chinese" as separate cuisines, and "Asian" must not match "South Indian"
    by sharing letters.
    """
    if not cuisine:
        return _all_true(df)
    needle = cuisine.strip().casefold()
    if not needle:
        return _all_true(df)
    matched = df["cuisines"].map(
        lambda values: any(str(v).strip().casefold() == needle for v in (values or []))
    )
    return matched.astype(bool)


def match_budget(df: pd.DataFrame, budgets: tuple[str, ...] | None) -> pd.Series:
    """Equality on the derived tier.

    An unpriced restaurant has ``budget_tier is None`` and is excluded by
    ``isin`` -- correct, since it was never bucketed and must not claim a tier.
    """
    if not budgets:
        return _all_true(df)
    return df["budget_tier"].isin(budgets).astype(bool)


def match_rating(df: pd.DataFrame, min_rating: float) -> pd.Series:
    """``rating >= min_rating``, with an explicit decision about unrated rows.

    Edge case 2.11: ``NaN >= 0.0`` is False in pandas, so a naive comparison
    would drop every new/unrated restaurant even when the user set no floor at
    all. That is an accident of comparison semantics, not an intent, so
    ``min_rating == 0`` skips the filter entirely and unrated restaurants stay
    in. Once the user sets any real floor, unrated rows drop out -- an unknown
    rating cannot be shown to clear a bar the user explicitly asked for.
    """
    if min_rating <= 0.0:
        return _all_true(df)
    return (pd.to_numeric(df["rating"], errors="coerce") >= min_rating).fillna(False).astype(bool)


def match_extras(df: pd.DataFrame, extras: tuple[str, ...]) -> pd.Series:
    """Intersection against derived `tags`, using OR rather than AND.

    Extras are soft (architecture §7.1): asking for "family-friendly" and
    "quick service" -- which pull in opposite directions in practice -- must not
    require both and return nothing. A restaurant matching *any* requested tag
    qualifies, and rung 1 of the ladder drops extras entirely before any firmer
    constraint is touched, so they are also the first thing given up.

    An extra that is not in the derived vocabulary at all (edge case 2.13, e.g.
    a free-text "vegan") simply matches nothing rather than raising.
    """
    if not extras:
        return _all_true(df)
    wanted = {str(e).strip().casefold() for e in extras if str(e).strip()}
    if not wanted:
        return _all_true(df)
    matched = df["tags"].map(
        lambda values: bool(wanted & {str(v).strip().casefold() for v in (values or [])})
    )
    return matched.astype(bool)


# --------------------------------------------------------------------------
# The relaxation ladder
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Constraints:
    location: str | None
    budgets: tuple[str, ...] | None
    min_rating: float
    cuisine: str | None
    extras: tuple[str, ...]


def _adjacent_tiers(tier: str) -> tuple[str, ...]:
    """The requested tier plus its neighbours on the low/medium/high scale.

    Architecture §7.1 illustrates this as "medium -> medium|high", but widening
    in one direction only cannot work for `high`, which has nothing above it --
    and edge case 2.9 requires `high` to widen into `medium`. Adjacency is
    therefore two-directional, which does mean `medium` widens to all three
    tiers and so stops discriminating. That is the honest consequence of being
    the middle of a three-tier scale, and the rung is recorded in the
    relaxation list either way.
    """
    if tier not in BUDGET_TIERS:
        return (tier,)
    index = BUDGET_TIERS.index(tier)
    lo = max(index - 1, 0)
    hi = min(index + 1, len(BUDGET_TIERS) - 1)
    return BUDGET_TIERS[lo : hi + 1]


def relaxation_ladder(prefs: UserPreferences):
    """Yield ``(note, constraints)`` for each rung, cumulatively relaxed.

    Rung 0 yields ``note=None`` (nothing given up yet). The order is exactly
    architecture §7.1's: extras, budget, rating, location, cuisine -- loosest
    intent first, cuisine last because it is usually the firmest.

    The rating rung expands into several yields: §7.1 specifies steps of 0.5 and
    a floor of 3.0, and a single step from a 4.8 request would stop at 4.3 and
    never reach that floor, which edge case 2.10 expects it to.
    """
    state = _Constraints(
        location=prefs.location,
        budgets=(prefs.budget,) if prefs.budget else None,
        min_rating=float(prefs.min_rating),
        cuisine=prefs.cuisine,
        extras=tuple(prefs.extras),
    )
    yield None, state

    if state.extras:
        dropped = ", ".join(state.extras)
        state = replace(state, extras=())
        yield f"ignored your extras ({dropped})", state

    if state.budgets and len(state.budgets) == 1:
        widened = _adjacent_tiers(state.budgets[0])
        if widened != state.budgets:
            state = replace(state, budgets=widened)
            yield f"widened budget to {'|'.join(widened)}", state

    while state.min_rating > RATING_FLOOR:
        lowered = max(state.min_rating - RATING_RELAX_STEP, RATING_FLOOR)
        state = replace(state, min_rating=lowered)
        yield f"lowered the minimum rating to {lowered:.1f}", state

    if state.location:
        previous = state.location
        state = replace(state, location=None)
        yield f"widened the search beyond {previous} to all of Bangalore", state

    if state.cuisine:
        previous = state.cuisine
        state = replace(state, cuisine=None)
        yield f"dropped the {previous} cuisine filter", state


def _mask_for(df: pd.DataFrame, c: _Constraints, threshold: int) -> pd.Series:
    return (
        match_location(df, c.location, threshold)
        & match_cuisine(df, c.cuisine)
        & match_budget(df, c.budgets)
        & match_rating(df, c.min_rating)
        & match_extras(df, c.extras)
    )


def rank_candidates(
    candidates: pd.DataFrame,
    mean_rating: float,
    vote_prior: int = DEFAULT_VOTE_PRIOR,
) -> pd.DataFrame:
    """Order by Bayesian score, deterministically.

    Ties are broken by votes then name (edge case 2.17): two runs of an
    identical query must hand the LLM the identical shortlist, or its ranking
    looks unstable to the user across repeated requests.
    """
    if candidates.empty:
        return candidates.copy()
    scored = candidates.copy()
    scored["score"] = bayesian_score(scored, mean_rating, vote_prior)
    ordered = scored.sort_values(
        by=["score", "votes", "name"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    return ordered.drop(columns="score")


def filter_candidates(
    df: pd.DataFrame,
    prefs: UserPreferences,
    *,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    min_candidates: int = DEFAULT_MIN_CANDIDATES,
    fuzzy_threshold: int = DEFAULT_FUZZY_THRESHOLD,
    vote_prior: int = DEFAULT_VOTE_PRIOR,
) -> tuple[pd.DataFrame, list[str]]:
    """Shortlist restaurants for `prefs`, relaxing constraints only as needed.

    Returns the candidates and the human-readable relaxations that were applied
    to reach them. Both halves matter: the notes go into the prompt so the model
    can be honest about an imperfect match, and into the UI so the user is not
    silently shown results they did not ask for.

    The returned frame can hold fewer than `min_candidates`, including zero
    (edge cases 2.14 and 2.15). The floor is the target that stops the ladder
    early, not a promise about the dataset -- a genuinely sparse neighbourhood
    returns what it has, and a query with no matches anywhere returns an empty
    frame plus the full relaxation list rather than raising.
    """
    mean_rating = dataset_mean_rating(df)
    applied: list[str] = []
    subset = df.iloc[0:0]

    for note, constraints in relaxation_ladder(prefs):
        if note is not None:
            applied.append(note)
        subset = df[_mask_for(df, constraints, fuzzy_threshold)]
        if len(subset) >= min_candidates:
            break

    # Each rung only ever removes a constraint, so the shortlist grows (or holds)
    # monotonically down the ladder; the frame we exit with is the largest seen.
    if applied:
        log.info("Relaxations applied for %r: %s", prefs, applied)

    ranked = rank_candidates(subset, mean_rating, vote_prior)
    return ranked.head(max_candidates).reset_index(drop=True), applied
