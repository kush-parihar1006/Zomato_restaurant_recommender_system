"""Streamlit presentation layer (architecture §2).

Form in, cards out. Every decision this module makes is a display decision: the
shortlist, the relaxation ladder, the model call, the grounding check and the
fallback all live behind `pipeline.get_recommendations`, and the strings all
live in `presentation.py`. Run it with:

    streamlit run src/ui/app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# `streamlit run src/ui/app.py` executes this file as a script, so Streamlit puts
# src/ui on sys.path -- not the project root, which is what `src.` imports need.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import DEFAULT_FUZZY_THRESHOLD, try_get_settings  # noqa: E402
from src.data.loader import get_budget_cuts, get_restaurants  # noqa: E402
from src.engine.filtering import location_vocabulary, resolve_location  # noqa: E402
from src.engine.llm import ModelNotFoundError  # noqa: E402
from src.engine.pipeline import get_recommendations  # noqa: E402
from src.models import RecommendationResult, UserPreferences  # noqa: E402
from src.ui.presentation import (  # noqa: E402
    ANY_CUISINE,
    ANY_LOCATION,
    FALLBACK_NOTICE,
    RELAXATION_INTRO,
    budget_choices,
    card_html,
    cuisine_vocabulary,
    empty_state_message,
    header_html,
    relaxation_lines,
    results_head_html,
    scope_message,
    state_card_html,
    tag_vocabulary,
)
from src.ui.theme import inject_theme  # noqa: E402

log = logging.getLogger(__name__)

# Exactly one of RESULT / SCOPE / ERROR is set per submission; they are the three
# mutually exclusive outcomes. Results live in session state so that a later
# widget interaction -- which reruns the whole script -- redraws them instead of
# clearing them (edge case 5.10).
RESULT_KEY = "result"
PREFS_KEY = "prefs"
SCOPE_KEY = "scope_query"
ERROR_KEY = "error"
BUSY_KEY = "busy"

GENERIC_ERROR = (
    "Something went wrong while building your recommendations. The details have "
    "been logged. Please try again, or adjust your filters."
)


# --------------------------------------------------------------------------
# Cached data access
# --------------------------------------------------------------------------


@st.cache_data(show_spinner="Loading the Bangalore restaurant dataset…")
def load_restaurants() -> pd.DataFrame:
    """The Phase 1 Parquet file, read once per process (architecture §10).

    Without this, Streamlit's rerun-on-every-interaction model would re-read the
    file for each slider nudge (edge case 5.10). The 574 MB source is never
    touched here at all -- that is ingestion's job, and it is offline.
    """
    return get_restaurants()


@st.cache_data(show_spinner=False)
def load_budget_cuts() -> dict[str, float]:
    """Percentile cut points written into the Parquet metadata at ingestion."""
    return get_budget_cuts()


# --------------------------------------------------------------------------
# Input
# --------------------------------------------------------------------------


def preference_form(
    df: pd.DataFrame, cuts: dict[str, float]
) -> tuple[bool, UserPreferences, str | None]:
    """Render the preference form; return (submitted, preferences).

    The form sits in the main column, directly above the results it produces, so
    one click moves the eye from the question to the answer without crossing
    into a different pane.

    Location is a dropdown only. Constraining the input is a stronger guarantee
    than validating free text: a value picked from the dataset's own
    neighbourhoods cannot be out of scope, which is the other half of
    architecture §1.1's design response.

    Every vocabulary is read from `df` rather than hardcoded (edge case 5.2), and
    nothing is marked required: an untouched form is a valid "no preference"
    query, which is the whole point of `UserPreferences` having no required
    fields (edge case 5.1).
    """
    budgets = budget_choices(cuts)

    with st.form("preferences"):
        st.subheader("What are you looking for?")

        # Two columns per row: the inputs would otherwise push the submit
        # button, and with it the results, below the fold.
        left, right = st.columns(2)
        with left:
            neighbourhood = st.selectbox(
                "Neighbourhood", [ANY_LOCATION, *location_vocabulary(df)]
            )
        with right:
            cuisine = st.selectbox("Cuisine", [ANY_CUISINE, *cuisine_vocabulary(df)])

        left, right = st.columns(2)
        with left:
            budget_label = st.selectbox("Budget", list(budgets))
        with right:
            min_rating = st.slider(
                "Minimum rating",
                min_value=0.0,
                max_value=5.0,
                value=0.0,
                step=0.5,
                help="0 includes restaurants that are too new to be rated.",
            )

        extras = st.multiselect(
            "Extras",
            tag_vocabulary(df),
            help=(
                "Soft preferences: a restaurant matching any one of them "
                "qualifies, and they are the first thing given up if too few "
                "places match."
            ),
        )

        submitted = st.form_submit_button(
            "Find restaurants",
            type="primary",
            use_container_width=True,
            # Streamlit runs one script per session, so a double-click cannot
            # produce two *concurrent* calls -- the second interrupts and
            # reruns. It can still spend a second request, which is what
            # Phase 6's response cache is for (edge cases 5.4, 6.1).
            disabled=st.session_state.get(BUSY_KEY, False),
        )

    prefs = UserPreferences(
        location=None if neighbourhood == ANY_LOCATION else neighbourhood,
        budget=budgets[budget_label],
        cuisine=None if cuisine == ANY_CUISINE else cuisine,
        min_rating=min_rating,
        extras=list(extras),
    )
    return submitted, prefs


def handle_submit(df: pd.DataFrame, prefs: UserPreferences) -> None:
    """Run the pipeline for one submission and record its single outcome."""
    for key in (RESULT_KEY, SCOPE_KEY, ERROR_KEY):
        st.session_state.pop(key, None)
    st.session_state[PREFS_KEY] = prefs

    settings = try_get_settings()
    threshold = settings.fuzzy_threshold if settings else DEFAULT_FUZZY_THRESHOLD

    # Out-of-scope check, before the pipeline rather than after it. An
    # unresolved location is the one case the relaxation ladder would answer
    # misleadingly: rung 4 drops the location entirely, so asking for Delhi
    # would return Bangalore restaurants "relaxed beyond Delhi" (edge case 2.4).
    # The dropdown cannot currently produce such a value -- this is the §1.1
    # safety net for any future free-text entry point, kept rather than deleted
    # because losing it silently is the expensive mistake.
    if prefs.location and not resolve_location(
        location_vocabulary(df), prefs.location, threshold
    ).resolved:
        log.info("Out-of-scope location requested: %r", prefs.location)
        st.session_state[SCOPE_KEY] = prefs.location
        return

    st.session_state[BUSY_KEY] = True
    try:
        with st.spinner("Shortlisting restaurants and asking the model to rank them…"):
            st.session_state[RESULT_KEY] = get_recommendations(prefs, df, settings=settings)
    except ModelNotFoundError as exc:
        # Deliberately not folded into the generic handler: a retired model id is
        # a configuration error with a known fix, and architecture §9 requires it
        # to read differently from an outage.
        log.error("Configured model id is not served: %s", exc)
        st.session_state[ERROR_KEY] = (
            f"The configured model id is not available from the provider: {exc}\n\n"
            "This is a configuration problem, not an outage. Update `MODEL` in "
            "`.env` — see https://console.groq.com/docs/deprecations."
        )
    except Exception:
        # Architecture §9 catalogs the *known* failure modes, all of which the
        # pipeline already degrades through. This is the boundary for the
        # unknown ones, so a bug surfaces as a message rather than a traceback
        # rendered into the page (edge case 5.5).
        log.exception("Unhandled error while building recommendations")
        st.session_state[ERROR_KEY] = GENERIC_ERROR
    finally:
        st.session_state[BUSY_KEY] = False


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def render_card(position: int, rec) -> None:
    """One recommendation card (problem statement, "Output Display").

    Rendered as a single HTML surface because the design nests the name, the
    metadata row, the explanation, pastel tag pills and a disclosure inside one
    rounded card; Streamlit's own containers cannot hold that without CSS keyed
    to its internal test ids. All dataset and model text is HTML-escaped in
    `card_html`.
    """
    st.markdown(card_html(position, rec), unsafe_allow_html=True)


def render_result(result: RecommendationResult, prefs: UserPreferences) -> None:
    """Render one pipeline result: notices first, then summary, then cards.

    The fallback badge and the relaxation notice are independent conditions --
    one is about provider availability, the other about data sparsity -- so both
    can apply at once and neither suppresses the other (edge case 5.6).
    """
    # Guarded on there being cards to label: the badge exists to stop a templated
    # explanation reading as AI-written, and the pipeline also reports
    # `source="fallback"` for a zero-match result, where nothing was ranked and
    # nothing was explained. Claiming a dataset ranking there would be noise.
    if result.source == "fallback" and result.recommendations:
        st.warning(FALLBACK_NOTICE, icon="⚠️")

    if result.relaxations:
        st.info(
            "\n".join([RELAXATION_INTRO, "", *relaxation_lines(result)]),
            icon="ℹ️",
        )

    if not result.recommendations:
        st.markdown(
            state_card_html("🍃", "No matches", empty_state_message(prefs)),
            unsafe_allow_html=True,
        )
        return

    st.markdown(
        results_head_html(len(result.recommendations), result.summary),
        unsafe_allow_html=True,
    )
    # However many came back is however many render: fewer than five is a valid
    # outcome of a thin candidate set, not a failure to pad (edge case 5.7).
    for position, rec in enumerate(result.recommendations, start=1):
        render_card(position, rec)


def render_state() -> None:
    """Draw whichever outcome the last submission recorded."""
    if SCOPE_KEY in st.session_state:
        st.markdown(
            state_card_html(
                "🗺️", "Bangalore only", scope_message(st.session_state[SCOPE_KEY])
            ),
            unsafe_allow_html=True,
        )
        return
    if ERROR_KEY in st.session_state:
        st.error(st.session_state[ERROR_KEY], icon="🚨")
        return
    if RESULT_KEY in st.session_state:
        render_result(st.session_state[RESULT_KEY], st.session_state[PREFS_KEY])
        return
    st.markdown(
        state_card_html(
            "🍽️",
            "Ready when you are",
            "Set your preferences above and hit <strong>Find restaurants</strong>. "
            "Leave everything as it is to see Bangalore's best-reviewed places.",
        ),
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Bangalore Restaurant Recommender", page_icon="🍽️", layout="wide"
    )
    inject_theme()
    logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s %(message)s")

    try:
        df = load_restaurants()
        cuts = load_budget_cuts()
    except FileNotFoundError as exc:
        # Architecture §9, row 1: name the fix rather than the exception.
        st.markdown(header_html(), unsafe_allow_html=True)
        st.error(f"{exc}", icon="🚨")
        st.code("python scripts/ingest.py", language="bash")
        st.stop()
        return

    st.markdown(
        header_html(len(df), int(df["location"].nunique())), unsafe_allow_html=True
    )

    submitted, prefs = preference_form(df, cuts)
    if submitted:
        handle_submit(df, prefs)

    st.divider()
    render_state()


if __name__ == "__main__":
    main()
