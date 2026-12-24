# Deployment Plan — Vercel

Plan for serving this project from Vercel. It is written to be executed in order; each
phase leaves the project deployable-or-not in a verifiable way, like the build order in
[implementation-plan.md](implementation-plan.md).

---

## 0. What this plan actually deploys, and why it is not the Streamlit app

**Streamlit's server cannot run on Vercel Functions, and no amount of configuration
changes that.** Streamlit is a stateful, long-lived process: it keeps `st.session_state`
per browser session in memory, keeps `@st.cache_data` in the same process, and re-executes
the whole script on every widget interaction over a persistent WebSocket. Vercel Functions
are invocation-scoped. Vercel's 2026 WebSocket support is for request-shaped handlers
(FastAPI, Flask), not for hosting another framework's event loop and session table.

So deploying *this project* on Vercel means splitting it the way Vercel is shaped:

```
┌──────────────────────────────────────────────────────────────┐
│  STATIC FRONTEND  (Vercel CDN)                               │
│  The Google Stitch export, wired to fetch()                  │
│  public/index.html + app.js + the pastel CSS already designed │
└───────────────────────────────┬──────────────────────────────┘
                                │  POST /api/recommend  (JSON)
┌───────────────────────────────▼──────────────────────────────┐
│  PYTHON FUNCTION  (Vercel, api/index.py)                     │
│  FastAPI wrapper over the EXISTING engine:                   │
│  filter → prompt → Groq → parse → fallback                   │
│  reads data/processed/restaurants.parquet from the bundle    │
└──────────────────────────────────────────────────────────────┘
```

**The engine does not change.** `src/engine/*`, `src/data/*`, `src/models.py` and
`src/config.py` contain no Streamlit import — only `src/ui/app.py` and `src/ui/theme.py`
do. The whole recommendation path is already a pure function of
`(UserPreferences, DataFrame)`, and `RecommendationResult` is a pydantic model, so the API
layer is a thin adapter rather than a rewrite. That property is what makes this cheap, and
it is why Phase 2 below is short.

**What is lost:** the Streamlit widgets, and with them `st.session_state` and
`@st.cache_data`. State moves to the browser. The relaxation notice, the fallback badge,
the empty states and the grounding guarantees all survive untouched — they live in the
engine and in the response payload, not in the UI layer.

**Keep the Streamlit app.** `streamlit run src/ui/app.py` stays the local development and
demo path. This plan adds a deployment target; it does not replace the app.

---

## Phase 1 — Ship the data with the code

**Goal:** the function can read the dataset without touching Hugging Face.

Today `data/processed/*.parquet` is in `.gitignore`, so a fresh clone — which is what
Vercel builds — has no dataset and the app dies on the ingest error. Ingesting at build
time is not an option: it downloads 574 MB and will exceed build time and disk on any
reasonable plan.

| Task | Detail |
|---|---|
| Un-ignore the artifact | Remove `data/processed/*.parquet` from `.gitignore`; commit the 641 KB file |
| Record provenance | Note in the commit which `scripts/ingest.py` run produced it, so a stale artifact is identifiable |
| Decide on pyarrow | Optional: convert the Parquet to gzipped JSON at build and drop `pyarrow`, cutting the function bundle from **209 MB to 116 MB** and ~0.5 s off cold start. Only worth it if the bundle limit becomes a problem |

**Exit criteria:** `git clone` into a clean directory, `pip install -r requirements.txt`,
`python scripts/smoke.py` — succeeds with no ingest step.

---

## Phase 2 — The API function

**Goal:** `POST /api/recommend` returns the same result the Streamlit app renders.

| Task | Detail |
|---|---|
| `api/index.py` | FastAPI app at module top level — Vercel's Python runtime detects `app` in `api/index.py` and serves it at `/api` |
| Module-level dataset | Load the DataFrame **once at import**, not per request. Vercel reuses a warm container across invocations, so this is the serverless equivalent of `@st.cache_data` |
| Request model | Reuse `UserPreferences` directly as the request body — it is already a pydantic model with every field optional |
| Response | `RecommendationResult.model_dump()`, as-is. `summary`, `recommendations`, `relaxations` and `source` are exactly what the frontend needs, including the fallback flag |
| Scope check | Call `resolve_location` before the pipeline and return the out-of-scope message as a distinct response field, mirroring `handle_submit` |
| Error mapping | `ModelNotFoundError` → 500 with an attributable message; everything else already degrades inside the pipeline |
| Vocabularies | `GET /api/options` returning neighbourhoods, cuisines, tags and budget bands, so the frontend's dropdowns stay data-derived rather than hardcoded (edge case 5.2) |

```python
# api/index.py
from fastapi import FastAPI
from src.data.loader import get_restaurants
from src.engine.pipeline import get_recommendations
from src.models import UserPreferences

app = FastAPI()
DF = get_restaurants()          # once per container, ~1.0 s, reused while warm

@app.post("/api/recommend")
def recommend(prefs: UserPreferences):
    return get_recommendations(prefs, DF).model_dump()
```

> **Verify the mount prefix first.** Vercel's docs disagree on this: the Python runtime
> page lists `api/` among the detected entrypoint locations and says `api/index.py` serves
> `/api`, while the FastAPI page lists only the project root, `src/` and `app/`. Whether
> your routes need the `/api` prefix in the decorator or get it from the mount depends on
> which applies. Settle it with one `vercel dev` request before building the frontend
> against a path that 404s in production.

**Latency budget, measured locally:**

| Step | Cold | Warm |
|---|---|---|
| import pandas, pyarrow, rapidfuzz, groq | 1.36 s | — |
| read the Parquet | 1.04 s | — |
| filter 12,453 rows | 0.03 s | 0.03 s |
| Groq call + parse | 1.9 s | 1.9 s |
| **total** | **~4.3 s** | **~2 s** |

That fits comfortably inside a 60 s function. Set `maxDuration` explicitly anyway, and
**confirm the current ceiling for your plan on Vercel's own limits page** — the published
figures for Hobby have changed more than once and the docs disagree with older changelogs.

**Exit criteria:** `curl -X POST localhost:3000/api/recommend -d '{"location":"Indiranagar","extras":["party"]}'`
under `vercel dev` returns 5 grounded recommendations; with `GROQ_API_KEY` unset it
returns results with `"source": "fallback"`.

---

## Phase 3 — The frontend

**Goal:** the pastel design, served statically, talking to the API.

The [Stitch export](../stitch_bangalore_restaurant_recommender/) is already a Tailwind
frontend — it is HTML, not a mockup. This phase wires it up rather than designing anything.

| Task | Detail |
|---|---|
| Base page | Start from `1._search/code.html`; keep the Tailwind config block, it carries the whole palette |
| Pin Tailwind | Replace the `cdn.tailwindcss.com` script with a built stylesheet — the CDN build is explicitly not for production |
| Form wiring | Populate dropdowns from `GET /api/options`; build the request body from form state |
| Results | Render cards from the response. `src/ui/presentation.py` is the reference for every display string: `rating_label`, `cost_label`, `tier_label` already handle the `null` rating and cost cases (edge cases 5.8, 5.9) |
| Notices | `relaxations` → the sky banner from `3._results_with_notices`; `source === "fallback"` → the butter banner. Both can show at once (edge case 5.6) |
| Empty / scope states | `4._no_matches` for an empty list; the scope message for an unresolved location |
| Loading | `5._loading` skeletons — the one screen the Streamlit build could not do, since a blocked script cannot animate |
| Escaping | Use `textContent` or a templating library, never `innerHTML` with dataset strings. Five names begin with `#` and one contains a backtick; the same hazard `escape_html` handles server-side |

**Exit criteria:** every state renders against a stubbed API before the real one is wired:
5 cards, 1 card, 0 cards, relaxations, fallback, out-of-scope, unrated/unpriced.

---

## Phase 4 — Project configuration

| File | Contents |
|---|---|
| `.python-version` | `3.13` — matches local development; Vercel defaults to 3.12 otherwise |
| `requirements.txt` | **Drop `streamlit` for the function build.** It is 38 MB of dependency the API never imports. Keep a separate `requirements-dev.txt` for the local Streamlit app |
| `vercel.json` | `functions: { "api/index.py": { "maxDuration": 30, "memory": 1024 } }`, plus a rewrite sending `/` to the static frontend |
| Environment | `GROQ_API_KEY` as a Vercel environment variable, set for Production **and** Preview — a preview deploy without it silently serves fallback results, which looks like a bug |
| `.vercelignore` | Exclude `documents/`, `tests/`, `stitch_*/` from the function bundle |

**Bundle size, measured:** pandas 71 MB + pyarrow 93 MB + numpy 33 MB + rapidfuzz 7.5 MB
+ pydantic 3.8 MB + groq 1 MB ≈ **209 MB**. Within Vercel's current 500 MB Python limit,
but above the legacy 250 MB figure, so verify which applies to your plan before assuming
headroom.

---

## Phase 5 — Verification

| Check | How |
|---|---|
| Local parity | `vercel dev`, then the Phase 3 state checklist against the real API |
| Preview deploy | Push a branch; walk the same checklist on the preview URL |
| Cold start | First request after idle — confirm it stays inside `maxDuration` |
| Fallback | Temporarily unset `GROQ_API_KEY` on Preview; results must still render, badged |
| Dead model id | Set `MODEL` to a retired id; must return an attributable error, not a silent fallback (architecture §9) |
| Rate limit | Fire ~20 requests in a minute; Groq's free tier should start returning 429 and the response should flip to `"source": "fallback"` rather than erroring |

---

## Phase 6 — Guardrails before sharing the URL

The Streamlit app ran on your machine for one user. A public URL is a public endpoint that
spends **your** Groq quota, and the free tier caps tokens per day.

| Risk | Mitigation |
|---|---|
| Quota drain by strangers or bots | Rate-limit per IP at the edge; cache identical preference payloads (architecture §10's cost lever, still unbuilt) |
| Cost surprise | Vercel spend limits; Groq usage alerts |
| Key exposure | The key lives only in Vercel's environment; never in the frontend bundle. Verify it does not appear in the deployed JS |

---

## Known weak points of this plan

1. **Two frontends to maintain.** The Streamlit UI and the static one will drift. If the
   Vercel deploy becomes the real product, retire `src/ui/app.py` to a dev tool rather
   than keeping both honest.
2. **Cold starts are user-visible.** ~4.3 s on an idle container, most of it dependency
   import. Fluid compute or a keep-warm ping reduces it; nothing removes it.
3. **Phase 3 is the real work.** Phases 1, 2 and 4 are a day's work at most; rebuilding
   the form, the card list and six states in JavaScript is where the time goes. That cost
   is the actual price of Vercel, and it buys a CDN frontend and a stateless API.
4. **A persistent host avoids all of it.** Streamlit Community Cloud, Render or a
   container host runs `streamlit run src/ui/app.py` unchanged — Phase 1 alone would be
   the entire plan. Worth re-reading once Phase 3's scope is real to you.
