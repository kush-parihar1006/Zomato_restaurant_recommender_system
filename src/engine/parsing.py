"""Response parsing and grounding enforcement (architecture §7.4).

Pure: takes raw model text plus the candidate frame and returns validated,
dataset-authoritative recommendations. No network, no retry orchestration --
retries live in the pipeline, so this stays trivially testable.
"""

from __future__ import annotations

import json
import logging
import re

import pandas as pd
from pydantic import ValidationError

from src.models import (
    EnrichedRecommendation,
    Recommendation,
    RecommendationResponse,
)

log = logging.getLogger(__name__)

# Models emit fences despite being told not to (edge case 4.8). Non-greedy so a
# response containing several fenced blocks yields the first complete one.
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class ResponseParseError(ValueError):
    """The response could not be turned into grounded recommendations.

    Carries `detail` for the corrective retry: appending the actual validation
    error to the conversation tells the model what to fix, which a generic
    "that was invalid" cannot.
    """

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.detail = detail or message


def extract_json(text: str) -> str:
    """Pull the JSON body out of a response, tolerating markdown fences."""
    if not text or not text.strip():
        raise ResponseParseError("Model returned an empty response")

    stripped = text.strip()
    fenced = _FENCE.search(stripped)
    if fenced:
        return fenced.group(1).strip()

    # Unfenced but with prose around it: take the outermost braces.
    start, end = stripped.find("{"), stripped.rfind("}")
    if start == -1 or end <= start:
        raise ResponseParseError(
            "No JSON object found in the response",
            detail=f"Response contained no JSON object. Received: {stripped[:200]}",
        )
    return stripped[start : end + 1]


def _normalize(name: str) -> str:
    return " ".join(str(name).split()).casefold()


def _resolve_candidate(
    rec: Recommendation, candidates: pd.DataFrame, by_name: dict[str, list[int]]
) -> int | None:
    """Map a recommendation to a candidate row position, or None if ungrounded.

    Prefers the echoed `id`, because names repeat across chain outlets and a
    name-only join can silently attach one outlet's rating and address to
    another's explanation. Falls back to a normalized name match so a model that
    drops the id still works -- and normalizing matters: a trailing space or a
    case difference is cosmetic drift, not a hallucination (edge case 4.11).
    """
    if rec.id is not None and 0 <= rec.id < len(candidates):
        # Trust the id only if the name is consistent with it; a model that
        # shuffles ids would otherwise mislabel every row silently.
        if _normalize(candidates.iloc[rec.id]["name"]) == _normalize(rec.name):
            return rec.id
        log.warning(
            "Recommendation id %d names %r but candidate %d is %r; falling back "
            "to name matching", rec.id, rec.name, rec.id,
            candidates.iloc[rec.id]["name"],
        )

    positions = by_name.get(_normalize(rec.name))
    if not positions:
        return None
    if len(positions) > 1:
        log.warning(
            "Name %r matches %d candidates and no usable id was returned; "
            "using the highest-ranked", rec.name, len(positions),
        )
    return positions[0]


def _enrich(rec: Recommendation, row: pd.Series, position: int) -> EnrichedRecommendation:
    """Overwrite the model's numbers with the dataset's and attach display fields.

    Unconditional, per architecture §7.4 step 4: the dataset is ground truth and
    "overwrite only when it looks wrong" would need its own fragile heuristic
    (edge case 4.13). The discrepancy is not surfaced to the user.
    """
    rating = row["rating"]
    cost = row["cost_for_two"]
    return EnrichedRecommendation(
        id=position,
        name=str(row["name"]),
        cuisine=rec.cuisine,
        rating=None if pd.isna(rating) else float(rating),
        cost_for_two=None if pd.isna(cost) else float(cost),
        explanation=rec.explanation,
        address=str(row["address"]),
        location=str(row["location"]),
        service_types=list(row["service_types"]),
        votes=int(row["votes"]),
        budget_tier=row["budget_tier"],
        tags=list(row["tags"]),
    )


def parse_response(
    raw: str, candidates: pd.DataFrame
) -> tuple[str, list[EnrichedRecommendation]]:
    """Run architecture §7.4's four steps in order.

    Raises `ResponseParseError` when the response cannot be salvaged, including
    when every recommendation turns out to be ungrounded -- "all hallucinated"
    is a failure, not an empty success (edge case 4.12).
    """
    body = extract_json(raw)

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise ResponseParseError(
            f"Response was not valid JSON: {exc}",
            detail=f"Your previous reply was not valid JSON ({exc}). Return JSON only.",
        ) from exc

    try:
        validated = RecommendationResponse.model_validate(payload)
    except ValidationError as exc:
        raise ResponseParseError(
            f"Response did not match the schema: {exc.error_count()} error(s)",
            detail=(
                "Your previous reply did not match the required schema:\n"
                f"{exc}\nReturn JSON matching the schema exactly."
            ),
        ) from exc

    by_name: dict[str, list[int]] = {}
    for position, name in enumerate(candidates["name"]):
        by_name.setdefault(_normalize(name), []).append(position)

    grounded: list[EnrichedRecommendation] = []
    dropped: list[str] = []
    seen: set[int] = set()
    for rec in validated.recommendations:
        position = _resolve_candidate(rec, candidates, by_name)
        if position is None:
            dropped.append(rec.name)
            continue
        if position in seen:
            # Two entries resolving to one candidate would show the user the
            # same restaurant twice.
            log.warning("Duplicate recommendation for candidate %d (%r)", position, rec.name)
            continue
        seen.add(position)
        grounded.append(_enrich(rec, candidates.iloc[position], position))

    if dropped:
        log.warning(
            "Dropped %d ungrounded recommendation(s) not in the candidate set: %s",
            len(dropped), dropped,
        )

    if not grounded:
        raise ResponseParseError(
            "Every recommendation was ungrounded",
            detail=(
                "None of the restaurants you named were in the candidate list. "
                f"You returned: {dropped}. Recommend ONLY from the candidates "
                "given, echoing each `id`."
            ),
        )

    return validated.summary, grounded
