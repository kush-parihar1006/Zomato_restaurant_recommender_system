"""End-to-end smoke test for the recommendation pipeline (Phase 4 exit criteria).

Runs the full path from the command line, before any UI exists:

    python scripts/smoke.py                      # golden path
    python scripts/smoke.py --no-key             # forced fallback
    python scripts/smoke.py --model bogus-model  # retired-id behaviour
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings  # noqa: E402
from src.data.loader import get_restaurants  # noqa: E402
from src.engine.llm import ModelNotFoundError, build_client, verify_model  # noqa: E402
from src.engine.pipeline import get_recommendations  # noqa: E402
from src.models import UserPreferences  # noqa: E402

QUERY = UserPreferences(
    location="Koramangala", budget="medium", cuisine="Italian", min_rating=4.0
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-key", action="store_true", help="force the fallback path")
    parser.add_argument("--model", help="override MODEL, e.g. a retired id")
    parser.add_argument("--verify-model", action="store_true", help="check the id is served")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(message)s")

    overrides: dict = {}
    if args.no_key:
        # A syntactically present but invalid key, which is what a revoked key
        # looks like: Settings requires the field to be non-empty.
        overrides["groq_api_key"] = "invalid-key-for-smoke-test"
    if args.model:
        overrides["model"] = args.model
    settings = Settings(**overrides)

    print(f"model      : {settings.model}")
    print(f"max_tokens : {settings.max_tokens} (reasoning_effort={settings.reasoning_effort})")

    if args.verify_model:
        served = verify_model(build_client(settings), settings.model)
        print(f"model served: {served}")
        if not served:
            print("  -> not in the served list; check console.groq.com/docs/deprecations")

    df = get_restaurants()
    print(f"dataset    : {len(df):,} restaurants\n")

    try:
        result = get_recommendations(QUERY, df, settings=settings)
    except ModelNotFoundError as exc:
        # Deliberately not caught as a generic failure: a retired id is a
        # configuration error, and must read differently from an outage.
        print(f"\nMODEL ERROR (not an outage): {exc}")
        return 2

    label = "AI-generated" if result.source == "llm" else "FALLBACK (not AI-written)"
    print(f"source     : {result.source}  [{label}]")
    if result.relaxations:
        print("relaxations:")
        for note in result.relaxations:
            print(f"  - {note}")
    print(f"\nsummary: {result.summary}\n")

    if not result.recommendations:
        print("No recommendations (empty state).")
        return 0

    for n, rec in enumerate(result.recommendations, 1):
        rating = "unrated" if rec.rating is None else f"{rec.rating:.1f}"
        cost = "n/a" if rec.cost_for_two is None else f"Rs {rec.cost_for_two:,.0f}"
        print(f"{n}. {rec.name} - {rec.cuisine}")
        print(f"   {rating} ({rec.votes:,} votes) | {cost} for two | {rec.location}")
        print(f"   {rec.explanation}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
