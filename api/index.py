"""Vercel Python Function: the recommendation engine behind a JSON API.

Deployment plan Phase 2. This is an adapter, not a second implementation: the
shortlist, the relaxation ladder, the model call, the grounding check and the
deterministic fallback all stay in `src/engine`, which carries no Streamlit
import and already returns a pydantic model. Everything here is request
plumbing.

Local:   uvicorn api.index:app --reload
Vercel:  detected automatically (an `app` at module top level in api/index.py)
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Vercel executes this file directly, so the project root is not importable
# unless it is put on the path first -- the same insert scripts/ use.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from fastapi import APIRouter, FastAPI, HTTPException  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from src.config import DEFAULT_FUZZY_THRESHOLD, try_get_settings  # noqa: E402
from src.data.loader import get_budget_cuts, get_restaurants  # noqa: E402
from src.engine.filtering import location_vocabulary, resolve_location  # noqa: E402
from src.engine.llm import ModelNotFoundError  # noqa: E402
from src.engine.pipeline import get_recommendations  # noqa: E402
from src.models import RecommendationResult, UserPreferences  # noqa: E402
from src.ui.presentation import (  # noqa: E402
    budget_choices,
    cuisine_vocabulary,
    plain_text,
    scope_message,
    tag_vocabulary,
)

log = logging.getLogger(__name__)

GENERIC_ERROR = (
    "Something went wrong while building your recommendations. The details have "
    "been logged."
)

PUBLIC_DIR = Path(__file__).resolve().parents[1] / "public"


# --------------------------------------------------------------------------
# Dataset: loaded once per container, reused while warm
# --------------------------------------------------------------------------

_DATASET: tuple[pd.DataFrame, dict[str, float]] | None = None


def dataset() -> tuple[pd.DataFrame, dict[str, float]]:
    """The Parquet frame and its budget cut points, memoized per process.

    The serverless equivalent of `@st.cache_data`: Vercel reuses a warm
    container across invocations, so the ~1.0 s Parquet read is paid on a cold
    start and not per request.

    Loaded lazily rather than at import. A missing artifact would otherwise
    raise during module import, which fails every request with an opaque
    initialisation error instead of the one message that names the fix.
    """
    global _DATASET
    if _DATASET is None:
        _DATASET = (get_restaurants(), get_budget_cuts())
    return _DATASET


# --------------------------------------------------------------------------
# Wire types
# --------------------------------------------------------------------------


class BudgetOption(BaseModel):
    value: str | None
    label: str


class Options(BaseModel):
    """Everything the form needs, derived from the data (edge case 5.2)."""

    neighbourhoods: list[str]
    cuisines: list[str]
    tags: list[str]
    budgets: list[BudgetOption]
    restaurant_count: int
    neighbourhood_count: int


class ScopeNotice(BaseModel):
    query: str
    message: str


class RecommendPayload(BaseModel):
    """Exactly one of these is set.

    `out_of_scope` is kept separate from an empty result rather than collapsing
    into it: "that is not in Bangalore" and "nothing in Bangalore matched" need
    different answers (architecture §1.1, edge case 2.4), and the distinction has
    to survive the wire.
    """

    out_of_scope: ScopeNotice | None = None
    result: RecommendationResult | None = None


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

router = APIRouter()


@router.get("/options", response_model=Options)
def options() -> Options:
    df, cuts = dataset()
    return Options(
        neighbourhoods=list(location_vocabulary(df)),
        cuisines=cuisine_vocabulary(df),
        tags=tag_vocabulary(df),
        budgets=[
            BudgetOption(value=tier, label=label)
            for label, tier in budget_choices(cuts).items()
        ],
        restaurant_count=len(df),
        neighbourhood_count=int(df["location"].nunique()),
    )


@router.post("/recommend", response_model=RecommendPayload)
def recommend(prefs: UserPreferences) -> RecommendPayload:
    df, _ = dataset()
    settings = try_get_settings()
    threshold = settings.fuzzy_threshold if settings else DEFAULT_FUZZY_THRESHOLD

    # Before the pipeline, not after: rung 4 of the ladder drops the location
    # entirely, so an unresolvable one would come back as Bangalore results
    # "relaxed beyond Delhi".
    if prefs.location and not resolve_location(
        location_vocabulary(df), prefs.location, threshold
    ).resolved:
        log.info("Out-of-scope location requested: %r", prefs.location)
        return RecommendPayload(
            out_of_scope=ScopeNotice(
                query=prefs.location, message=plain_text(scope_message(prefs.location))
            )
        )

    try:
        return RecommendPayload(result=get_recommendations(prefs, df, settings=settings))
    except ModelNotFoundError as exc:
        # Not folded into the generic handler: a retired model id is a
        # configuration error with a known fix, and architecture §9 requires it
        # to read differently from an outage.
        log.error("Configured model id is not served: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=(
                f"The configured model id is not available from the provider: {exc}. "
                "Update MODEL in the environment; see "
                "https://console.groq.com/docs/deprecations"
            ),
        ) from exc
    except FileNotFoundError as exc:
        log.error("Dataset artifact missing: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - deliberate outer boundary
        # Architecture §9 catalogs the known failure modes, all of which the
        # pipeline degrades through on its own. This is the boundary for the
        # unknown ones, so a bug is a 500 with a logged traceback rather than a
        # stack trace on the wire (edge case 5.5).
        log.exception("Unhandled error while building recommendations")
        raise HTTPException(status_code=500, detail=GENERIC_ERROR) from exc


app = FastAPI(title="Bangalore Restaurant Recommender API", docs_url="/api/docs")

# Mounted twice on purpose. Vercel's docs disagree on whether an ASGI app in
# api/index.py receives paths with the /api prefix intact or stripped by the
# mount, and guessing wrong is a 404 in production that does not reproduce
# locally. Registering both spellings costs nothing and removes the question.
app.include_router(router, prefix="/api", tags=["api"])
app.include_router(router, tags=["api (unprefixed mount)"])

# Serves the frontend under `uvicorn api.index:app` so local development is one
# process on one origin. On Vercel the CDN serves /public and this never runs.
if PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")
