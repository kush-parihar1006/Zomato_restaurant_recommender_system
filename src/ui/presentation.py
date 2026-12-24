"""Pure view helpers for the Streamlit layer (architecture §2, presentation).

No Streamlit import and no I/O: every function here maps dataset or pipeline
values to display strings. That keeps them unit-testable without a browser, a
Parquet file or an API key -- the same reason Phase 2 keeps filtering
provider-free -- and it keeps `app.py` to wiring, which is what "no new
business logic in the UI layer" means in practice.
"""

from __future__ import annotations

import html

import pandas as pd

from src.config import RATING_FLOOR
from src.models import RecommendationResult, UserPreferences

# Sentinel labels for "no preference". They are display strings, never values:
# `app.py` maps them back to None before building `UserPreferences`, because
# Phase 2 reads an absent constraint as "no preference" (edge case 5.1).
ANY_LOCATION = "Anywhere in Bangalore"
ANY_CUISINE = "Any cuisine"
ANY_BUDGET = "Any budget"

FALLBACK_NOTICE = (
    "**Ranked from the dataset, not written by AI.** The language model was "
    "unavailable, so these are ordered by a rating/review-volume score and the "
    "descriptions are generated from the data."
)

RELAXATION_INTRO = "We couldn't match everything you asked for, so we:"


def scope_message(query: str) -> str:
    """The explicit out-of-scope message from architecture §1.1.

    Shown instead of an empty result list when a location does not resolve to
    any Bangalore neighbourhood at all (edge case 2.4). "No restaurants found"
    would be a true but useless answer to "Delhi": the honest answer is that
    the dataset never covered it.
    """
    return (
        f'"{escape_markdown(query.strip())}" isn\'t a neighbourhood in this dataset. '
        "This app covers **Bangalore only** — it is built on the Zomato Bangalore "
        "restaurants dataset, where *location* means a neighbourhood such as "
        "Koramangala or Indiranagar, not a city. Pick a neighbourhood from the "
        "dropdown, or search all of Bangalore."
    )


# Characters markdown (and Streamlit's `$...$` LaTeX extension) treats as
# syntax *anywhere* in a line. Deliberately excludes `.`, `-` and `(` : those
# occur constantly in ordinary prose, and escaping them would put visible
# backslashes through every explanation.
_INLINE_SYNTAX = frozenset("\\`*_[]~$")

# Only meaningful at the start of a line, where they open a heading, a list item
# or a quote.
_LEADING_SYNTAX = ("#", "-", "+", ">")


def plain_text(markdown: str) -> str:
    """Strip emphasis from copy written for a markdown renderer.

    The same strings serve two consumers now: Streamlit renders markdown, the
    JSON API does not, and a client showing `**Bangalore only**` with literal
    asterisks is worse than one showing plain prose. Converting at the boundary
    keeps one copy of the wording rather than two that drift.
    """
    out = str(markdown)
    for marker in ("**", "*", "`"):
        out = out.replace(marker, "")
    return out.replace("\\", "")


def escape_markdown(text: str) -> str:
    """Neutralize markdown control characters in model- or dataset-written text.

    Streamlit renders markdown in every text element, so a restaurant name is
    structured input, not a plain string. Five real names in the ingested data
    start with `#` (`#refuel`, `#L-81 Cafe`), which renders as an H1 heading,
    and one contains a backtick (``Pathumma`s Kitchen``), which opens a code
    span. Cross-cutting case X.3 is exactly this class of bug: a dataset value
    dropped into a structured format without an encoder.

    `$` is escaped too: Streamlit renders `$...$` as LaTeX, so two prices in one
    sentence silently become maths.
    """
    raw = str(text)
    escaped = "".join(f"\\{char}" if char in _INLINE_SYNTAX else char for char in raw)
    stripped = escaped.lstrip()
    if stripped.startswith(_LEADING_SYNTAX):
        indent = escaped[: len(escaped) - len(stripped)]
        escaped = f"{indent}\\{stripped}"
    return escaped


def budget_choices(cuts: dict[str, float]) -> dict[str, str | None]:
    """Label -> tier, with the rupee bands the tiers were actually cut at.

    The cut points come from the Parquet file's metadata rather than being
    hardcoded (architecture §5.5): they are percentiles of this ingestion run,
    so a re-ingested dataset must not leave the UI quoting stale bands. A file
    written without the metadata degrades to bare tier names rather than
    inventing numbers.
    """
    low_max, medium_max = cuts.get("low_max"), cuts.get("medium_max")
    if low_max is None or medium_max is None:
        return {ANY_BUDGET: None, "Low": "low", "Medium": "medium", "High": "high"}
    return {
        ANY_BUDGET: None,
        f"Low (up to ₹{low_max:,.0f} for two)": "low",
        f"Medium (₹{low_max:,.0f}–₹{medium_max:,.0f})": "medium",
        f"High (over ₹{medium_max:,.0f})": "high",
    }


def cuisine_vocabulary(df: pd.DataFrame) -> list[str]:
    """Distinct cuisines, from the data rather than a hardcoded list.

    Edge case 5.2 applies to every vocabulary the form offers, not only to
    neighbourhoods: a list baked into the UI drifts out of sync with the data
    it claims to describe.
    """
    return sorted(
        {
            str(c).strip()
            for values in df["cuisines"]
            for c in (values or [])
            if str(c).strip()
        }
    )


def tag_vocabulary(df: pd.DataFrame) -> list[str]:
    """Distinct derived tags, for the extras multiselect (architecture §5.4)."""
    return sorted(
        {
            str(t).strip()
            for values in df["tags"]
            for t in (values or [])
            if str(t).strip()
        }
    )


def rating_label(rating: float | None, votes: int) -> str:
    """Phrase a rating, including the absence of one.

    Edge case 5.9: an unrated restaurant must not render as `0.0`, which reads
    as a real and terrible score, nor as `NaN`, which reads as a broken app.
    `0` votes is reported too, since a rating nobody voted on is weak evidence
    and the card should not imply otherwise.
    """
    if rating is None or pd.isna(rating):
        return "Not yet rated"
    if votes <= 0:
        return f"{rating:.1f} ★ (no votes yet)"
    if votes == 1:
        return f"{rating:.1f} ★ (1 vote)"
    return f"{rating:.1f} ★ ({votes:,} votes)"


def cost_label(cost: float | None) -> str:
    """Phrase a cost, including the absence of one (edge case 5.8)."""
    if cost is None or pd.isna(cost):
        return "Cost not available"
    return f"₹{cost:,.0f} for two"


def tier_label(tier: str | None) -> str:
    return f"{tier} budget" if tier else "budget unknown"


def empty_state_message(prefs: UserPreferences) -> str:
    """Name the most limiting constraint and suggest a loosening (§9).

    This runs only after the full relaxation ladder returned nothing, which
    bounds what can still be binding: the ladder has already dropped extras,
    cuisine and location entirely, so naming those would send the user to
    change a filter that was no longer applied. Only two constraints survive
    the last rung -- the rating floor, which stops at 3.0 and never goes below
    it, and the widened budget tier -- so those are the only two worth naming.
    """
    if prefs.min_rating > 0:
        return (
            f"No restaurants matched, even after widening every other filter. The "
            f"minimum rating is the binding constraint: the search lowers it only as "
            f"far as {RATING_FLOOR:.1f}, never below. Try setting it to 0 to include "
            "unrated and lower-rated places."
        )
    if prefs.budget:
        return (
            f"No restaurants matched, even after widening every other filter. The "
            f"{prefs.budget} budget tier is the binding constraint. Try "
            f'"{ANY_BUDGET}" to search across all price bands.'
        )
    return (
        "No restaurants matched, which is unexpected for a search with no filters "
        "left to relax. The dataset may not have been ingested correctly — try "
        "re-running `python scripts/ingest.py`."
    )


def relaxation_lines(result: RecommendationResult) -> list[str]:
    """The relaxations as markdown bullets, escaped for display.

    Architecture §7.1: silently returning results that don't match what was
    asked for is worse than returning fewer, so these are surfaced rather than
    logged. The notes are engine-written, but a neighbourhood or cuisine name
    is interpolated into them, so they go through the same escaping as any
    other dataset-derived string.
    """
    return [f"- {escape_markdown(note)}" for note in result.relaxations]


# --------------------------------------------------------------------------
# HTML fragments for the Stitch design
#
# The cards, header and empty states are rendered as HTML rather than as
# Streamlit containers: the design nests a name, a metadata row, pastel pills
# and a disclosure inside one rounded surface, and Streamlit cannot put its own
# widgets inside a single styled box without CSS that depends on its internal
# test ids. The alerts stay real `st.info`/`st.warning` calls, themed in
# `.streamlit/config.toml`.
#
# Everything dataset- or model-written that lands in these fragments goes
# through `escape_html` -- the HTML analogue of the markdown escaping above,
# and for the same reason (cross-cutting case X.3).
# --------------------------------------------------------------------------


def escape_html(text: str) -> str:
    """Escape text for an HTML text node or a quoted attribute.

    `quote=True` matters: `data-tag="..."` and a name such as `Pathumma\'s
    Kitchen` would otherwise close the attribute early.
    """
    return html.escape(str(text), quote=True)


def header_html(restaurants: int | None = None, neighbourhoods: int | None = None) -> str:
    """App header: pastel mark, title, lede, dataset line.

    The counts are optional so the header can also head the missing-Parquet
    screen, where there is no dataset to count yet but the page still needs its
    title above the error.
    """
    stats = (
        ""
        if restaurants is None or neighbourhoods is None
        else f'<p class="app-stats">{restaurants:,} restaurants across '
        f"{neighbourhoods} neighbourhoods</p>"
    )
    return f"""
<div class="app-header">
  <span class="mark" aria-hidden="true">
    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2F2A28"
         stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="12" cy="12" r="8"></circle>
      <circle cx="12" cy="12" r="4.5" stroke-opacity="0.5"></circle>
      <path d="M5 4v5a2 2 0 0 0 2 2h0a2 2 0 0 0 2-2V4"></path>
      <path d="M7 11v9"></path>
    </svg>
  </span>
  <h1>Bangalore Restaurant Recommender</h1>
</div>
<p class="app-lede">Tell us what you feel like eating and AI picks from
Bangalore's restaurants, explaining every choice.</p>
{stats}
"""


def results_head_html(count: int, summary: str) -> str:
    """Count heading plus the model's one-line summary."""
    noun = "recommendation" if count == 1 else "recommendations"
    return (
        f'<div class="results-head"><h2>{count} {noun}</h2>'
        f'<p class="results-summary">{escape_html(summary)}</p></div>'
    )


def state_card_html(glyph: str, heading: str, body: str) -> str:
    """The welcome, no-match and out-of-scope surfaces share one shape."""
    return (
        f'<div class="state-card"><div class="glyph" aria-hidden="true">{glyph}</div>'
        f"<h2>{escape_html(heading)}</h2><p>{body}</p></div>"
    )


def _tag_pills_html(tags) -> str:
    return "".join(
        f'<span class="rec-tag" data-tag="{escape_html(str(tag).strip().casefold())}">'
        f"{escape_html(tag)}</span>"
        for tag in tags
    )


def card_html(position: int, rec) -> str:
    """One recommendation card, matching the export's `article` element."""
    votes = (
        ""
        if rec.rating is None or pd.isna(rec.rating)
        else f'<span class="votes">({rec.votes:,} votes)</span>'
    )
    rating = rating_label(rec.rating, rec.votes)
    # rating_label already carries the vote count for the plain-text paths; the
    # card splits the two so the count can be set in muted type beside it.
    rating_head = rating.split(" (")[0]

    service = ""
    if rec.service_types:
        service = '<div class="rec-tags">' + "".join(
            f'<span class="rec-tag">{escape_html(t)}</span>' for t in rec.service_types
        ) + "</div>"

    return f"""
<div class="rec-card">
  <h3>{position}. {escape_html(rec.name)}</h3>
  <p class="rec-where">{escape_html(rec.cuisine)} · {escape_html(rec.location)}</p>
  <div class="rec-facts">
    <span class="rating">{escape_html(rating_head)} {votes}</span>
    <span class="sep" aria-hidden="true">·</span>
    <span>{escape_html(cost_label(rec.cost_for_two))}</span>
    <span class="sep" aria-hidden="true">·</span>
    <span class="tier">{escape_html(tier_label(rec.budget_tier))}</span>
  </div>
  <p class="rec-why">{escape_html(rec.explanation)}</p>
  <div class="rec-tags">{_tag_pills_html(rec.tags)}</div>
  <details>
    <summary>Address and service options</summary>
    <p>{escape_html(rec.address)}</p>
    {service}
  </details>
</div>
"""
