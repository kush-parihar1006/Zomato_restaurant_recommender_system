# Bangalore Restaurant Recommender

An AI dining assistant for Bangalore. You describe what you feel like — neighbourhood,
cuisine, budget, minimum rating, extras like *party* or *family-friendly* — and it
shortlists restaurants with deterministic filtering, then asks a language model to rank
the shortlist and explain each pick in a sentence or two.

The model never invents a restaurant: it only ever reorders and describes candidates
that filtering already selected, and every name it returns is checked back against that
shortlist before anything is shown. When the model is unavailable, the app still answers
— ranked by a Bayesian-smoothed rating and clearly labelled as not AI-written.

Built on the Zomato Bangalore dataset: **12,453 restaurants across 93 neighbourhoods and
107 cuisines**.

---

## Quickstart

Requires Python 3.13 (developed and tested on 3.13.14; 3.11+ should work) and a free
[Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/kush-parihar1006/restaurant_recommender.git
cd restaurant_recommender

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env             # then put your key in GROQ_API_KEY

streamlit run src/ui/app.py
```

The app opens at `http://localhost:8501`.

`requirements-dev.txt` installs the Streamlit app, the test suite and the ingestion
tooling; `requirements.txt` is the slimmer set the deployed API needs.

**The dataset artifact ships with the repo** — `data/processed/restaurants.parquet`, 641 KB
— so there is no build step before the first run. Rebuild it only if you want to re-ingest:

```bash
python scripts/ingest.py         # downloads 574 MB, takes a few minutes, runs offline
```

That 574 MB source is touched once, by that script, and never by the serving path.

**No API key?** The app still runs. You get dataset-ranked results behind a banner saying
they weren't written by AI, which is also the exact behaviour when Groq is rate-limiting
or down.

---

## How it works

```
         UserPreferences (neighbourhood, cuisine, budget, min rating, extras)
                                    │
   ┌────────────────────────────────▼────────────────────────────────┐
   │  FILTERING  src/engine/filtering.py                             │
   │  pandas masks + a 5-rung relaxation ladder → ≤20 candidates,    │
   │  ordered by Bayesian score. No network, no LLM, no API key.     │
   └────────────────────────────────┬────────────────────────────────┘
                                    │
   ┌────────────────────────────────▼────────────────────────────────┐
   │  PROMPT → LLM → PARSE  src/engine/{prompt,llm,parsing}.py       │
   │  candidates as JSON → Groq (openai/gpt-oss-120b) → validate →  │
   │  drop ungrounded names → overwrite rating/cost from the data    │
   └────────────────────────────────┬────────────────────────────────┘
                                    │ on any failure
   ┌────────────────────────────────▼────────────────────────────────┐
   │  FALLBACK  src/engine/ranking.py                                │
   │  same Bayesian score, templated explanations, labelled non-AI   │
   └─────────────────────────────────────────────────────────────────┘
```

**The relaxation ladder.** A query that matches too little isn't answered with an empty
page. Constraints are given up one at a time, loosest intent first, and whatever was
given up is reported to you above the results:

1. drop extras → 2. widen budget to adjacent tiers → 3. lower the minimum rating in
0.5 steps, never below 3.0 → 4. widen beyond the neighbourhood → 5. drop the cuisine

**The Bayesian score** is `(v/(v+m))·R + (m/(v+m))·C` with `m = 100` votes of prior. It
shrinks a thinly-evidenced rating toward the dataset mean, so a 5.0 from three votes
cannot outrank a 4.5 from four thousand. It orders the shortlist handed to the model, and
it is the whole ranking in fallback mode.

**Grounding.** Restaurant names are not unique — chains like Truffles and Barbeque Nation
appear repeatedly — so the model echoes back each candidate's shortlist position, and
results are joined on that rather than on the name. Any name not in the shortlist is
dropped and logged; the model's rating and price are discarded and replaced with the
dataset's.

### Derived fields

The dataset has no "family-friendly" column, so soft preferences are derived at
ingestion from the signals it does have:

| Tag | Rule |
|---|---|
| `family-friendly` | accepts table bookings and is a Casual Dining / Family Restaurant / Fine Dining |
| `quick service` | Quick Bites, Takeaway, Delivery or Food Court, or accepts online orders |
| `fine dining` | listed as Fine Dining |
| `cafe` | listed as a Cafe |
| `party` | Bar, Pub, Club, Lounge or Microbrewery (557 restaurants) |
| `highly rated` | rating ≥ 4.5 from ≥ 500 votes |

Budget tiers come from the 33rd and 66th percentiles of cost-for-two measured at
ingestion, not hardcoded: **low** ≤ ₹300, **medium** ₹300–₹500, **high** > ₹500.

---

## Layout

```
src/
  config.py            Settings (pydantic-settings) + tuning constants
  models.py            UserPreferences, Restaurant, Recommendation, …
  data/                offline ingestion: HF loader, cleaning, Parquet writer
  engine/              filtering, prompt, llm, parsing, ranking, pipeline
  ui/                  Streamlit app, pure view helpers, design tokens
api/
  index.py             FastAPI wrapper over the engine, for serverless deploys
public/
  index.html           static frontend for the API (pastel design, no build step)
  app.js, styles.css
scripts/
  ingest.py            rebuilds the Parquet artifact (optional; it ships committed)
  smoke.py             end-to-end pipeline check from the command line
tests/                 271 tests, no network or API key needed
documents/             problem statement, architecture, plan, edge cases
```

Exercise the pipeline without the UI:

```bash
python scripts/smoke.py                      # golden path
python scripts/smoke.py --no-key             # forced fallback
python scripts/smoke.py --verify-model       # is the configured model id still served?
```

---

## Configuration

Everything is optional except the key; defaults live in `src/config.py` and can be
overridden in `.env`. See `.env.example`.

| Variable | Default | Notes |
|---|---|---|
| `GROQ_API_KEY` | — | required for AI explanations; absent means fallback mode |
| `MODEL` | `openai/gpt-oss-120b` | **Groq retires model ids often** — check the [deprecations page](https://console.groq.com/docs/deprecations) |
| `MAX_TOKENS` | `4096` | must cover reasoning tokens, which never appear in the response |
| `MAX_CANDIDATES` | `20` | shortlist cap; what bounds prompt size and cost |
| `MIN_CANDIDATES` | `5` | the target that stops the relaxation ladder early |
| `FUZZY_THRESHOLD` | `85` | neighbourhood typo matching |

`gpt-oss-120b` is a reasoning model, and that detail bites: reasoning tokens count
against `MAX_TOKENS` but never appear in the response, so too small a budget returns an
empty string with `finish_reason="length"` rather than an error. The client reports that
as token exhaustion instead of letting it look like an outage.

---

## Tests

```bash
pytest          # 283 tests
```

No network and no API key — the LLM client is injected in tests, and filtering, prompt
building, parsing and ranking are pure functions over a 25-row fixture that reproduces
every data hazard (a `"NEW"` rating, a comma-formatted cost, a duplicate listing, an
unpriced restaurant).

---

## Design docs

Written before the code and kept in step with it:

- [`documents/problemstatement.md`](documents/problemstatement.md) — the requirement
- [`documents/architecture.md`](documents/architecture.md) — schema reality check, module
  design, failure-mode table
- [`documents/implementation-plan.md`](documents/implementation-plan.md) — phase-by-phase
  build order with exit criteria
- [`documents/edge-cases.md`](documents/edge-cases.md) — the catalog each phase is tested
  against
- [`documents/deployment-plan.md`](documents/deployment-plan.md) — how this is deployed,
  and why the Streamlit app cannot be the deployed artifact

The frontend follows a Google Stitch design, exported under
[`stitch_bangalore_restaurant_recommender/`](stitch_bangalore_restaurant_recommender/);
its palette and shape live in `.streamlit/config.toml` and `src/ui/theme.py`.

---

## Deploying

Streamlit needs a persistent process, so the two paths differ:

| Target | What runs |
|---|---|
| **Streamlit Community Cloud / Render / any container host** | `streamlit run src/ui/app.py`, unchanged |
| **Vercel / serverless** | `api/index.py` (the engine behind a JSON API) plus the static frontend in `public/` |

For the serverless path, set `GROQ_API_KEY` in the platform's environment and run it
locally first with:

```bash
uvicorn api.index:app --reload     # frontend and API on one origin, port 8000
```

[`documents/deployment-plan.md`](documents/deployment-plan.md) covers the phases, the
measured latency and bundle budgets, and the guardrails a public URL needs.

---

## Known limitations

- **Bangalore only.** Every row in the dataset is a Bangalore restaurant, so "location"
  means a neighbourhood, not a city. This is a property of the data, not a bug.
- **Ratings are a snapshot, not live data.** The source is a one-off scrape, so a
  restaurant may have closed or changed since.
- **No persistence.** No accounts, no favourites, no history.
- **Not yet built:** the in-session response cache, structured logging across degraded
  paths, and the final edge-case hardening pass (Phase 6 of the plan).
