"""Design tokens and the one CSS injection, from the Google Stitch design.

Source of the values: `stitch_bangalore_restaurant_recommender/`, whose Tailwind
config carries the palette, radii, shadows and type scale. Anything Streamlit
can theme natively lives in `.streamlit/config.toml` instead; this module covers
only what a theme option cannot express -- the card, the tag pills, the type
scale and the page frame.

Kept separate from `app.py` so the styling can be re-read against the export
without wading through application logic.
"""

from __future__ import annotations

import streamlit as st

# --------------------------------------------------------------------------
# Tokens (Stitch tailwind.config.theme.extend)
# --------------------------------------------------------------------------

SURFACE = "#FDFBF7"
INK = "#2F2A28"
CARD = "#FFFFFF"
SUBTLE = "#F6F1EA"
MUTED_INK = "#6B615C"
OUTLINE = "#E8E0D6"
PRIMARY = "#D98C7F"

BLUSH = "#F7D6D0"
MINT = "#CFE8DC"
BUTTER = "#FBEFC3"
LAVENDER = "#DED5F0"
SKY = "#D4E4F2"
# Not in the export. Stitch returned "Highly rated" as butter on one screen and
# mint on another, and both are already spoken for (cafe, family-friendly), so
# the sixth tag needed a sixth hue; apricot sits in the same pastel family.
APRICOT = "#F2D7C2"

# Tag -> pastel. The design assigns these per tag rather than per position, so
# a tag keeps its colour from one card to the next.
TAG_COLOURS: dict[str, str] = {
    "family-friendly": MINT,
    "quick service": SKY,
    "fine dining": BLUSH,
    "cafe": BUTTER,
    "party": LAVENDER,
    "highly rated": APRICOT,
}

CARD_SHADOW = (
    "0 12px 32px -8px rgba(47,42,40,0.06), 0 2px 10px -2px rgba(47,42,40,0.04)"
)

_FONTS = (
    "https://fonts.googleapis.com/css2?"
    "family=Fraunces:opsz,wght@9..144,600&family=DM+Sans:wght@400;500;600&display=swap"
)


def _tag_rules() -> str:
    return "\n".join(
        f'.rec-tag[data-tag="{tag}"] {{ background: {colour}; }}'
        for tag, colour in TAG_COLOURS.items()
    )


def inject_theme() -> None:
    """Emit the stylesheet. Call once, first thing in `main()`."""
    st.markdown(
        f"""
<style>
@import url('{_FONTS}');

:root {{
  --surface: {SURFACE};
  --ink: {INK};
  --card: {CARD};
  --subtle: {SUBTLE};
  --muted: {MUTED_INK};
  --outline: {OUTLINE};
  --primary: {PRIMARY};
  --blush: {BLUSH};
  --radius-card: 20px;
  --radius-control: 14px;
  --shadow-card: {CARD_SHADOW};
}}

/* ---- page frame: Stitch centres a 900px column -------------------------- */
.stMainBlockContainer,
[data-testid="stMainBlockContainer"] {{
  max-width: 900px;
  padding-top: 2.5rem;
  padding-bottom: 4rem;
}}
html, body, [data-testid="stAppViewContainer"] {{ background: var(--surface); }}
#MainMenu, footer, [data-testid="stHeader"] {{ background: transparent; }}

/* ---- type scale --------------------------------------------------------- */
h1, h2, h3 {{ font-family: 'Fraunces', Georgia, serif; letter-spacing: -0.25px; }}
h1 {{ font-size: 36px !important; line-height: 44px !important; }}
h2 {{ font-size: 24px !important; line-height: 32px !important; }}
h3 {{ font-size: 20px !important; line-height: 28px !important; }}

/* ---- header ------------------------------------------------------------- */
.app-header {{ display: flex; align-items: center; gap: 16px; margin-bottom: 8px; }}
.app-header .mark {{
  width: 44px; height: 44px; flex: 0 0 44px;
  display: inline-flex; align-items: center; justify-content: center;
  background: var(--blush); border-radius: 9999px;
  box-shadow: 0 4px 12px -4px rgba(47,42,40,0.08);
}}
.app-header h1 {{ margin: 0; }}
.app-lede {{ font-size: 17px; line-height: 27px; color: var(--ink); margin: 0 0 4px; }}
.app-stats {{
  font-size: 13px; line-height: 20px; color: var(--muted);
  font-variant-numeric: tabular-nums; margin: 0;
}}

/* ---- the search card is the form itself --------------------------------- */
[data-testid="stForm"] {{
  background: rgba(247, 214, 208, 0.45);
  border: none;
  border-radius: var(--radius-card);
  padding: 24px;
  box-shadow: 0 10px 28px -10px rgba(47,42,40,0.06);
}}
[data-testid="stForm"] h2 {{ font-size: 20px !important; line-height: 28px !important; }}
[data-testid="stForm"] label p {{
  font-size: 12px !important; font-weight: 500; color: var(--muted) !important;
}}
[data-testid="stForm"] [data-baseweb="select"] > div,
[data-testid="stForm"] [data-baseweb="input"] {{
  background: var(--card);
  border-radius: var(--radius-control);
  box-shadow: 0 1px 4px rgba(47,42,40,0.05);
}}
[data-testid="stForm"] button[kind="primaryFormSubmit"] {{
  box-shadow: 0 6px 16px -4px rgba(217,140,127,0.45);
  font-weight: 600;
}}

/* ---- results header ----------------------------------------------------- */
.results-head h2 {{ margin: 0 0 4px; }}
.results-summary {{
  font-size: 17px; line-height: 27px; color: var(--muted); margin: 0;
}}

/* ---- recommendation card ------------------------------------------------ */
.rec-card {{
  background: var(--card);
  border-radius: var(--radius-card);
  padding: 24px;
  margin-bottom: 16px;
  box-shadow: var(--shadow-card);
}}
.rec-card h3 {{ margin: 0 0 4px; color: var(--ink); }}
.rec-where {{ font-size: 13px; line-height: 20px; color: var(--muted); margin: 0 0 8px; }}
.rec-facts {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 4px 16px;
  font-size: 13px; line-height: 20px; font-variant-numeric: tabular-nums;
  margin-bottom: 16px;
}}
.rec-facts .rating {{ font-weight: 600; }}
.rec-facts .votes, .rec-facts .tier, .rec-facts .sep {{ color: var(--muted); }}
/* The explanation is the product, so it is the largest body text on the card. */
.rec-why {{ font-size: 17px; line-height: 27px; color: var(--ink); margin: 0 0 16px; }}
.rec-tags {{ display: flex; flex-wrap: wrap; gap: 8px; }}
.rec-tag {{
  display: inline-flex; align-items: center;
  padding: 4px 16px; border-radius: 9999px;
  background: var(--subtle); color: var(--ink);
  font-size: 12px; font-weight: 500; letter-spacing: 0.1px;
}}
{_tag_rules()}
.rec-card details {{ margin-top: 16px; padding-top: 12px; border-top: 1px solid var(--outline); }}
.rec-card summary {{
  cursor: pointer; list-style: none;
  font-size: 13px; font-weight: 500; color: var(--muted);
}}
.rec-card summary::-webkit-details-marker {{ display: none; }}
.rec-card summary::after {{ content: " ⌄"; }}
.rec-card details[open] summary::after {{ content: " ⌃"; }}
.rec-card details p {{ font-size: 13px; line-height: 20px; margin: 12px 0 8px; }}
.rec-card details .rec-tag {{ padding: 4px 8px; }}

/* ---- empty / welcome states --------------------------------------------- */
.state-card {{
  background: var(--card);
  border-radius: var(--radius-card);
  padding: 40px 24px;
  text-align: center;
  box-shadow: var(--shadow-card);
}}
.state-card .glyph {{
  width: 72px; height: 72px; margin: 0 auto 16px;
  display: flex; align-items: center; justify-content: center;
  font-size: 32px; background: var(--subtle); border-radius: 9999px;
}}
.state-card h2 {{ margin: 0 0 8px; }}
.state-card p {{
  font-size: 17px; line-height: 27px; color: var(--muted);
  max-width: 48ch; margin: 0 auto;
}}

/* ---- alerts: themed in config.toml, shaped here -------------------------- */
[data-testid="stAlert"] {{ border-radius: var(--radius-card); }}
[data-testid="stAlert"] > div {{ padding: 16px 20px; }}
[data-testid="stAlert"] p {{ font-size: 15px; line-height: 24px; }}

hr {{ border-color: var(--outline); }}
</style>
""",
        unsafe_allow_html=True,
    )
