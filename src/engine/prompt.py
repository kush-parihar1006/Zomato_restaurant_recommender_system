"""Prompt construction (architecture §7.2).

Pure: builds the message list and makes no network call. Returns the
OpenAI/Groq chat shape -- `[{"role": "system", ...}, {"role": "user", ...}]` --
which the Groq SDK takes directly.
"""

from __future__ import annotations

import json
import logging

import pandas as pd

from src.config import DEFAULT_MAX_PROMPT_TOKENS, DEFAULT_MAX_RECOMMENDATIONS
from src.models import UserPreferences

log = logging.getLogger(__name__)

# Exactly the fields the model needs to rank and explain. `address` and
# `service_types` are deliberately absent: they inform display only and are
# re-joined after parsing in Phase 4. Every field dropped here is tokens saved
# on every request, and the cap on prompt size is the main cost lever (§10).
#
# `location` is the exception to that rule and is worth its ~20 characters a
# row. Without it a request naming a neighbourhood put the model in an
# impossible position: asked to report whether the location constraint held,
# but shown no candidate location to check it against. It filled the gap by
# guessing -- a shortlist entirely inside Indiranagar was summarised as "their
# exact neighborhoods aren't provided, so the location filter was relaxed",
# contradicting both the data and the relaxation list the UI renders beside it.
CANDIDATE_FIELDS = (
    "id",
    "name",
    "location",
    "cuisines",
    "rating",
    "votes",
    "cost_for_two",
    "budget_tier",
    "rest_types",
    "dish_liked",
    "tags",
)

# Characters per token, measured against the live API: a 6,869-character prompt
# billed 2,103 input tokens, i.e. 3.27. Rounded down to 3.0 so the estimate errs
# high -- a guard that under-counts is worse than useless.
CHARS_PER_TOKEN = 3.0

SYSTEM_PROMPT = """You are a restaurant recommendation assistant for Bangalore.

Rules:
- Recommend ONLY restaurants from the provided candidate list. Never invent a
  restaurant, rating, or cost.
- Rank by fit to the user's stated preferences, not by rating alone. A 4.2-rated
  restaurant matching the requested cuisine and budget beats an unrelated 4.8.
- Treat `votes` as confidence: a 4.9 with 12 votes is weaker evidence than a 4.4
  with 3,000.
- Whether constraints were relaxed is stated explicitly above the candidate
  list. Report it as given: if relaxations were applied, say so plainly rather
  than implying a perfect match; if none were, do not suggest otherwise.
- Describe only what the candidate fields actually show. Never infer how the
  shortlist was filtered, and never claim a field is missing or unknown when it
  is present in the candidate data. If you cannot verify something from the
  candidates given, leave it out of the summary.
- The summary is 1-2 plain sentences written for the diner. Never echo the
  prompt's own labels back at them: "Relaxations applied: ..." is a field name,
  not a sentence.
- Each explanation: 1-2 sentences, specific to THIS restaurant. Cite concrete
  details (dishes it is known for, cost, restaurant type). Never generic filler.
- A null rating means the restaurant is new and unrated, not bad. Say so rather
  than treating it as a low score.
- Echo each recommendation's `id` exactly as given in the candidate list.
  Restaurant names repeat across outlets, so the id is what identifies which
  one you mean.
- Respond with valid JSON only, matching the schema given."""


class EmptyCandidateSetError(ValueError):
    """Raised when prompt building is asked to rank nothing.

    Edge case 3.4: the pipeline must short-circuit to the empty-state path
    before reaching here. Building a prompt that asks a model to rank an empty
    list invites it to invent restaurants to fill the gap -- the exact failure
    the grounding rule exists to prevent. Failing loudly keeps that contract
    boundary explicit rather than relying on every caller to remember it.
    """


def serialize_candidates(candidates: pd.DataFrame) -> list[dict]:
    """Project candidates to `CANDIDATE_FIELDS` as JSON-safe Python objects.

    `NaN` becomes `None` so it encodes as JSON `null`. This is not cosmetic:
    `json.dumps(float("nan"))` emits a bare `NaN` token, which is not valid JSON
    and which a strict parser on the model's side can reject outright.
    """
    columns = [c for c in CANDIDATE_FIELDS if c != "id"]
    records: list[dict] = []
    for position, row in enumerate(candidates[columns].to_dict(orient="records")):
        # Position in the shortlist, not a dataset column: restaurant names are
        # not unique (chain outlets), so the model needs a handle that is.
        record: dict = {"id": position}
        for field, value in row.items():
            if isinstance(value, (list, tuple)):
                # Empty stays `[]` rather than being dropped (edge case 3.1):
                # "no known dishes" is information, not a missing field.
                record[field] = [str(v) for v in value]
            elif value is None or (isinstance(value, float) and pd.isna(value)):
                record[field] = None
            elif isinstance(value, float):
                # Costs are whole rupees, so 450.0 wastes two characters on every
                # row. Ratings keep their decimal: they are a 0-5 scale and an
                # integer 4 reads as a different kind of value than 4.0.
                if field == "cost_for_two" and value.is_integer():
                    record[field] = int(value)
                else:
                    record[field] = round(value, 1)
            elif hasattr(value, "item"):
                record[field] = value.item()  # numpy scalar -> Python scalar
            else:
                record[field] = value
        records.append(record)
    return records


def _preferences_block(prefs: UserPreferences) -> str:
    """Render only the preferences the user actually stated.

    Printing `location=None` invites the model to treat the absence as a
    constraint it should comment on.
    """
    stated: list[str] = []
    if prefs.location:
        stated.append(f"location={prefs.location}")
    if prefs.budget:
        stated.append(f"budget={prefs.budget}")
    if prefs.cuisine:
        # Free text is passed through verbatim (edge case 3.7). Phase 2 already
        # did the structured matching; interpreting nuance is the model's job.
        stated.append(f"cuisine={prefs.cuisine}")
    if prefs.min_rating > 0:
        stated.append(f"min_rating={prefs.min_rating}")
    if prefs.extras:
        stated.append(f"extras={list(prefs.extras)}")
    return "Preferences: " + (", ".join(stated) if stated else "none stated")


def build_user_message(
    candidates: pd.DataFrame,
    prefs: UserPreferences,
    relaxations: list[str],
    max_recommendations: int = DEFAULT_MAX_RECOMMENDATIONS,
) -> str:
    parts = [_preferences_block(prefs)]

    # Always stated, in both directions. Edge case 3.6 was right that a bare
    # "Relaxations applied: []" reads as a hint that something was given up --
    # but omitting the line entirely leaves the model to infer the answer, and
    # it inferred wrongly: a shortlist that satisfied every stated preference
    # was described as the product of a relaxed location filter. Saying "none"
    # in words costs a handful of tokens and removes the inference.
    if relaxations:
        parts.append("Relaxations applied: " + json.dumps(relaxations, ensure_ascii=False))
    else:
        parts.append(
            "Relaxations applied: none. Every candidate below satisfies the "
            "stated preferences exactly."
        )

    # ensure_ascii=False keeps "Café" and non-Latin dish names intact rather
    # than ballooning them into \uXXXX escapes (edge case 3.3). json.dumps also
    # handles the 925 names containing apostrophes (edge case 3.2) -- hand-built
    # interpolation is what breaks on "Mom's Kitchen".
    payload = json.dumps(
        serialize_candidates(candidates), ensure_ascii=False, separators=(",", ":")
    )
    parts.append(f"Candidates (JSON):\n{payload}")

    # "up to N" rather than "N": a sparse neighbourhood can leave one candidate
    # (edge case 3.5), and demanding five from a list of one is an invitation to
    # invent four.
    parts.append(
        f"Return up to {max_recommendations} recommendations, ranked by fit, as JSON:\n"
        '{"summary": "...", "recommendations": [{"id", "name", "cuisine", '
        '"rating", "cost_for_two", "explanation"}]}'
    )
    return "\n\n".join(parts)


def estimate_tokens(messages: list[dict]) -> int:
    """Conservative character-based estimate of a message list's input tokens.

    A guard, not accounting. Exact counting would need the model's tokenizer,
    which is not worth a dependency to answer "is the 20-candidate cap still
    bounding prompt size as designed?".
    """
    characters = sum(len(m["role"]) + len(m["content"]) for m in messages)
    return int(characters / CHARS_PER_TOKEN) + 1


def build_messages(
    candidates: pd.DataFrame,
    prefs: UserPreferences,
    relaxations: list[str] | None = None,
    *,
    max_recommendations: int = DEFAULT_MAX_RECOMMENDATIONS,
    max_prompt_tokens: int = DEFAULT_MAX_PROMPT_TOKENS,
) -> list[dict]:
    """Build the chat messages for a candidate shortlist.

    Raises `EmptyCandidateSetError` on an empty shortlist (edge case 3.4).

    If the estimate exceeds `max_prompt_tokens`, candidates are dropped from the
    tail until it fits. Phase 2 hands the frame over in Bayesian-score order, so
    the tail is the weakest end -- trimming there costs the least. A pathological
    row cannot blow the budget for every request it lands in (edge case 3.8),
    and an over-budget prompt is trimmed rather than sent and truncated by the
    API, which would strand the cost with no usable response.
    """
    if candidates.empty:
        raise EmptyCandidateSetError(
            "build_messages() requires at least one candidate; the caller should "
            "route an empty shortlist to the empty-state path instead"
        )

    relaxations = list(relaxations or [])
    trimmed = candidates

    while True:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_user_message(
                    trimmed, prefs, relaxations, max_recommendations
                ),
            },
        ]
        estimate = estimate_tokens(messages)
        if estimate <= max_prompt_tokens or len(trimmed) == 1:
            break
        trimmed = trimmed.iloc[:-1]

    if len(trimmed) < len(candidates):
        log.warning(
            "Prompt budget %d tokens exceeded: trimmed %d of %d candidates "
            "(estimate now %d)",
            max_prompt_tokens, len(candidates) - len(trimmed), len(candidates), estimate,
        )
    return messages
