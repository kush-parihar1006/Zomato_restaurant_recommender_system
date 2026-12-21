"""Pipeline orchestrator (architecture §8).

Wires filter -> prompt -> LLM -> parse, with one corrective retry and a
deterministic fallback. The contract is that it always returns a
`RecommendationResult`: the only exception it lets escape is a misconfigured
model id, which no amount of degrading can paper over.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.config import Settings, try_get_settings
from src.engine.filtering import filter_candidates
from src.engine.llm import (
    AuthenticationFailedError,
    LLMError,
    ModelNotFoundError,
    call_llm,
)
from src.engine.parsing import ResponseParseError, parse_response
from src.engine.prompt import build_messages
from src.engine.ranking import dataset_mean_rating, rank_deterministic
from src.models import RecommendationResult, UserPreferences

log = logging.getLogger(__name__)

EMPTY_SUMMARY = (
    "No restaurants matched, even after relaxing every constraint. Try a different "
    "neighbourhood or cuisine."
)

# Satisfies `Settings`' min_length when no real key exists, so the rest of the
# configuration (model, caps, thresholds) still loads from the environment. It
# is never sent anywhere: `_refuse_without_key` short-circuits first.
KEYLESS_PLACEHOLDER = "no-api-key-configured"

NO_KEY_REASON = (
    "GROQ_API_KEY is not set, so the language model was never called. Set it in "
    ".env to get AI-written explanations."
)


def _refuse_without_key(messages, *, settings: Settings | None = None) -> str:
    """Stand-in for `call_llm` when no key is configured.

    Raising the same error a revoked key produces means the missing-key case
    rejoins the documented path (architecture §9, edge case 4.4) instead of
    needing a second, parallel degraded mode -- and in particular keeps the
    decision out of the UI layer.
    """
    raise AuthenticationFailedError(NO_KEY_REASON)


def _resolve_settings(settings: Settings | None) -> tuple[Settings, bool]:
    """Return usable settings plus whether the LLM is reachable at all."""
    if settings is not None:
        return settings, False
    resolved = try_get_settings()
    if resolved is not None:
        return resolved, False
    return Settings(groq_api_key=KEYLESS_PLACEHOLDER), True


def get_recommendations(
    prefs: UserPreferences,
    df: pd.DataFrame,
    *,
    settings: Settings | None = None,
    call=call_llm,
) -> RecommendationResult:
    """Produce recommendations for `prefs`, degrading rather than failing.

    `call` is injectable so the whole path can be tested without network access.

    With no `GROQ_API_KEY` configured the LLM is skipped entirely and the result
    is the deterministic ranking, flagged `source="fallback"` so the UI labels it
    honestly rather than passing a template off as AI-written.

    Raises `ModelNotFoundError` only. A retired model id fails every call
    identically, so falling back would hide a configuration error behind what
    looks like a permanent outage (edge case 4.7a). Every other LLM failure --
    rate limits, auth, timeouts, unparseable output -- is logged and degrades to
    `rank_deterministic`.
    """
    settings, keyless = _resolve_settings(settings)
    # `call is call_llm` so an injected test double is never silently replaced.
    if keyless and call is call_llm:
        call = _refuse_without_key
    candidates, relaxations = filter_candidates(
        df,
        prefs,
        max_candidates=settings.max_candidates,
        min_candidates=settings.min_candidates,
        fuzzy_threshold=settings.fuzzy_threshold,
        vote_prior=settings.vote_prior,
    )

    # Short-circuit before prompt building, which refuses an empty shortlist
    # rather than inviting the model to invent something to rank.
    if candidates.empty:
        log.info("No candidates for %r after relaxations %s", prefs, relaxations)
        return RecommendationResult(
            summary=EMPTY_SUMMARY,
            recommendations=[],
            relaxations=relaxations,
            source="fallback",
        )

    mean_rating = dataset_mean_rating(df)

    def _fallback(reason: str) -> RecommendationResult:
        log.warning("Falling back to deterministic ranking: %s", reason)
        summary, picks = rank_deterministic(
            candidates,
            prefs,
            mean_rating,
            vote_prior=settings.vote_prior,
            limit=settings.max_recommendations,
        )
        return RecommendationResult(
            summary=summary,
            recommendations=picks,
            relaxations=relaxations,
            source="fallback",
        )

    messages = build_messages(
        candidates,
        prefs,
        relaxations,
        max_recommendations=settings.max_recommendations,
        max_prompt_tokens=settings.max_prompt_tokens,
    )

    try:
        raw = call(messages, settings=settings)
    except ModelNotFoundError:
        raise
    except AuthenticationFailedError as exc:
        return _fallback(f"API key rejected ({exc})")
    except LLMError as exc:
        return _fallback(f"{type(exc).__name__}: {exc}")

    try:
        summary, picks = parse_response(raw, candidates)
    except ResponseParseError as first_error:
        log.warning("First response unusable: %s", first_error)
        # Exactly one corrective retry, with the specific error appended so the
        # model knows what to fix (edge cases 4.9, 4.15).
        corrective = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": first_error.detail},
        ]
        try:
            retry_raw = call(corrective, settings=settings)
            summary, picks = parse_response(retry_raw, candidates)
        except (ResponseParseError, LLMError) as second_error:
            return _fallback(f"retry also failed ({second_error})")

    return RecommendationResult(
        summary=summary,
        recommendations=picks,
        relaxations=relaxations,
        source="llm",
    )
