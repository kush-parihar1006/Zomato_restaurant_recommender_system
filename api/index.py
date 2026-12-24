"""Vercel Python Function: the recommendation engine behind a JSON API.

Deployment plan Phase 2. This is an adapter, not a second implementation: the
shortlist, the relaxation ladder, the model call, the grounding check and the
deterministic fallback all stay in `src/engine`, which carries no Streamlit
import and already returns a pydantic model. Everything here is request
plumbing.

Local:   uvicorn api.index:app --reload
Vercel:  the entrypoint is declared in pyproject.toml ([tool.vercel]), because
         the FastAPI preset serves one ASGI app and does not scan api/.
"""

from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path

# Vercel executes this file directly, so the project root is not importable
# unless it is put on the path first -- the same insert scripts/ use.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import APIRouter, FastAPI, HTTPException  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

# Everything below this line is the project's own code and its heavy third-party
# dependencies. It is imported defensively, which is not the usual practice and
# is deliberate here: on Vercel an exception raised while importing the
# entrypoint is not reported as a Python error at all. The platform answers
# every route -- including FastAPI's own /docs -- with an opaque
# FUNCTION_INVOCATION_FAILED and no traceback on the wire, which is unreadable
# without dashboard access. Catching the import turns an unloadable deployment
# into one that boots and can explain itself at /api/health.
_IMPORT_ERROR: str | None = None
try:
    import pandas as pd

    from src.config import (
        DEFAULT_FUZZY_THRESHOLD,
        DEFAULT_PARQUET_PATH,
        try_get_settings,
    )
    from src.data.loader import get_budget_cuts, get_restaurants
    from src.engine.filtering import location_vocabulary, resolve_location
    from src.engine.llm import ModelNotFoundError
    from src.engine.pipeline import get_recommendations
    from src.models import RecommendationResult, UserPreferences
    from src.ui.presentation import (
        budget_choices,
        cuisine_vocabulary,
        plain_text,
        scope_message,
        tag_vocabulary,
    )
except Exception:  # noqa: BLE001 - the whole point is to survive any of them
    _IMPORT_ERROR = traceback.format_exc()
    # Placeholders so the wire types below still resolve. pydantic evaluates
    # these annotations when it builds the model, so a missing name here would
    # trade the import error for a NameError and lose the diagnosis.
    RecommendationResult = BaseModel  # type: ignore[misc,assignment]
    UserPreferences = BaseModel  # type: ignore[misc,assignment]
    DEFAULT_PARQUET_PATH = Path("data/processed/restaurants.parquet")

log = logging.getLogger(__name__)

UNAVAILABLE = (
    "The API failed to start. GET /api/health for the cause."
)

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


class Health(BaseModel):
    """Enough to tell a broken deployment apart from a broken request.

    Reports configuration *presence*, never configuration values: that a Groq
    key is set is a deployment fact, the key itself is a secret and must never
    reach the wire.
    """

    ok: bool
    python: str
    cwd: str
    dataset_present: bool
    dataset_path: str
    restaurant_count: int | None = None
    groq_key_present: bool
    model_configured: bool
    bundle: list[str] = []
    import_error: str | None = None
    detail: str | None = None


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


@router.get("/health", response_model=Health)
def health() -> Health:
    """Liveness plus the two things that actually break this deployment.

    Deliberately never raises: a probe that 500s alongside everything else
    tells you nothing. A missing dataset or a cold-start import failure is
    reported as a readable payload instead.
    """
    root = Path(__file__).resolve().parents[1]
    try:
        bundle = sorted(q.name + ("/" if q.is_dir() else "") for q in root.iterdir())
    except OSError:
        bundle = []
    # Presence only. `bool` of the raw environment variable, never its value.
    groq_key_present = bool(os.environ.get("GROQ_API_KEY"))

    base = {
        "python": sys.version.split()[0],
        "cwd": os.getcwd(),
        "dataset_path": str(DEFAULT_PARQUET_PATH),
        "dataset_present": DEFAULT_PARQUET_PATH.exists(),
        "groq_key_present": groq_key_present,
        "bundle": bundle,
    }

    if _IMPORT_ERROR is not None:
        return Health(ok=False, model_configured=False, import_error=_IMPORT_ERROR, **base)

    try:
        df, _ = dataset()
    except Exception as exc:  # noqa: BLE001 - a probe reports, it does not fail
        log.exception("Health probe could not load the dataset")
        return Health(
            ok=False,
            model_configured=try_get_settings() is not None,
            detail=f"{type(exc).__name__}: {exc}",
            **base,
        )
    return Health(
        ok=True,
        restaurant_count=len(df),
        model_configured=try_get_settings() is not None,
        **{**base, "dataset_present": True},
    )


@router.get("/options", response_model=Options)
def options() -> Options:
    if _IMPORT_ERROR is not None:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)
    try:
        df, cuts = dataset()
    except FileNotFoundError as exc:
        # The dataset ships in the repo, so this means the build dropped it.
        # Named explicitly: an unhandled raise here is a bare
        # FUNCTION_INVOCATION_FAILED with nothing on the wire to act on.
        log.error("Dataset artifact missing: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - deliberate outer boundary
        log.exception("Unhandled error while building form options")
        raise HTTPException(status_code=500, detail=GENERIC_ERROR) from exc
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
    if _IMPORT_ERROR is not None:
        raise HTTPException(status_code=503, detail=UNAVAILABLE)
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

# Mounted twice on purpose. Under Vercel's FastAPI preset this app handles every
# request with the path intact, so /api/options is what arrives; under a plain
# api/ function mount the prefix can be stripped instead. Guessing wrong is a
# 404 in production that does not reproduce locally, and registering both
# spellings costs nothing and removes the question.
app.include_router(router, prefix="/api", tags=["api"])
app.include_router(router, tags=["api (unprefixed mount)"])

# Serves the frontend under `uvicorn api.index:app` so local development is one
# process on one origin. On Vercel the CDN serves /public and this never runs.
if PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="public")
