# System Architecture — AI-Powered Restaurant Recommendation System

Technical design for the system specified in [problemstatement.md](problemstatement.md). It maps the five required workflow stages (Data Ingestion → User Input → Integration Layer → Recommendation Engine → Output Display) onto concrete modules, and is grounded in the **actual schema** of the Hugging Face dataset rather than assumed fields.

---

## 1. Dataset Reality Check

Before any design decisions, the source dataset was inspected via the Hugging Face datasets server. Findings that constrain the architecture:

| Property | Value |
|---|---|
| Dataset | `ManikaSaini/zomato-restaurant-recommendation` |
| Rows | **51,717** (single `train` split) |
| Columns | 17 |
| Format / size | CSV, **~574 MB** |
| Geographic scope | **Bangalore only** |
| Dataset card | None published |

This is the well-known *Zomato Bangalore Restaurants* dataset. Three consequences drive the design:

### 1.1 "Location" means neighborhood, not city

The problem statement gives location examples as "Delhi, Bangalore", but every row in this dataset is a Bangalore restaurant. The `location` column holds **neighborhoods** — `Banashankari`, `Basavanagudi`, `Koramangala`, etc.

**Design response:** the UI presents location as a Bangalore-neighborhood selector populated from the dataset's distinct values, with city fixed to Bangalore and labelled as such. A free-text city entry outside the dataset returns an explicit "this dataset covers Bangalore only" message rather than silently empty results. This is a documented scope limitation, not a bug to work around.

### 1.2 Rows are not restaurants

The same restaurant appears once per `listed_in(type)` × `listed_in(city)` combination. *Jalsa, Banashankari* appears under `Buffet`, `Dining`, and others — identical in every other field. Treating 51,717 rows as 51,717 restaurants would produce a shortlist full of duplicates and waste LLM tokens recommending the same place repeatedly.

**Design response:** deduplicate at ingestion on `url`, aggregating the dropped `listed_in(type)` values into a `service_types` list so that signal is preserved rather than discarded.

**The url is not usable as-is.** Every row's `url` carries a per-row tracking token (`?context=<base64>`), so all 51,717 raw urls are distinct and a naive `groupby(url)` collapses nothing. The query string must be cut first; the base url is the real identity key. Measured result: **12,453 unique restaurants**.

A residual ~0.1% of rows still share name + location + address under *different* base urls, with differing ratings and vote counts — Zomato's own double-listings. Merging those would mean picking a winner between two ratings, so they are left distinct (see §5.2 hazard 5).

### 1.3 Two columns are nearly all of the 574 MB

`reviews_list` (serialized review tuples, often tens of KB per row) and `menu_item` carry the bulk of the file. Neither is needed for filtering or ranking.

**Design response:** drop both during ingestion, before the DataFrame is materialized for runtime use. The cleaned, deduplicated, column-pruned artifact is a few MB and is cached as Parquet. Ingestion is a one-time offline step; the serving path never touches the 574 MB original.

---

## 2. High-Level Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│  PRESENTATION LAYER — Streamlit (src/ui/app.py)                      │
│  Preference form:  neighborhood │ budget │ cuisine │ min rating │     │
│                    extras (family-friendly, quick service, …)         │
│  Results view:     ranked cards + AI explanation + summary            │
└────────────────────────────────┬─────────────────────────────────────┘
                                  │ UserPreferences
                                  ▼
┌──────────────────────────────────────────────────────────────────────┐
│  APPLICATION LAYER                                                    │
│                                                                        │
│   ┌──────────────┐   ┌───────────────────┐   ┌──────────────────┐ │
│   │  Validator     │──▶│  Filtering Engine   │──▶│  Prompt Builder    │ │
│   │  (pydantic)    │   │  + relaxation ladder│   │  (JSON candidates) │ │
│   └──────────────┘   └───────────────────┘   └─────────┬────────┘ │
│                         ≤ 20 candidates                    │           │
│                                                              ▼           │
│   ┌──────────────────┐   ┌─────────────────┐   ┌──────────────────┐ │
│   │  Formatter         │◀──│  Response Parser  │◀──│  LLM Client        │ │
│   │  (display schema)  │   │  (schema-checked) │   │  (Groq, retry)     │ │
│   └──────────────────┘   └─────────────────┘   └──────────────────┘ │
│                                      │ on failure                        │
│                                      ▼                                   │
│                          ┌─────────────────┐                          │
│                          │ Rule-based rank   │  ← deterministic fallback│
│                          │ (Bayesian score)  │                          │
│                          └─────────────────┘                          │
└────────────────────────────────▲─────────────────────────────────────┘
                                  │ clean DataFrame (in-process, cached)
┌────────────────────────────────┴─────────────────────────────────────┐
│  DATA LAYER — offline, run once                                       │
│   HF loader ──▶ prune columns ──▶ parse/coerce ──▶ dedup on url       │
│   (574 MB)      (drop reviews_list,   (rate, cost,    (+ aggregate     │
│                  menu_item, phone)     Yes/No, lists)   service_types) │
│                              ──▶ derive tiers & tags ──▶ restaurants.parquet │
└──────────────────────────────────────────────────────────────────────┘
```

**Layering rule:** the application layer is UI-agnostic — it accepts a `UserPreferences` object and returns `Recommendation` objects. Streamlit is one caller; a CLI or FastAPI endpoint can be added without touching the engine.

---

## 3. Technology Stack

| Concern | Choice | Rationale |
|---|---|---|
| Language | Python 3.11+ | Course context; `datasets` + `pandas` + LLM SDKs all first-class |
| Ingestion | `datasets` (Hugging Face) | Native loader for the source dataset; streaming mode avoids a full 574 MB materialization |
| Processing | `pandas` + `pyarrow` | Vectorized cleaning; Parquet read/write for the cached artifact |
| UI | `streamlit` | Form + card layout with no frontend build step; good demo ergonomics |
| LLM | Groq via the `groq` SDK | OpenAI-compatible API, very low latency, free tier sufficient for this project; serves open models (`openai/gpt-oss-*`) |
| Validation | `pydantic` v2 | One schema definition reused for input validation *and* LLM output parsing |
| Fuzzy matching | `rapidfuzz` | Neighborhood/cuisine spelling tolerance without an index |
| Config | `pydantic-settings` + `.env` | Typed config; keeps `GROQ_API_KEY` out of source control |
| Testing | `pytest` | Pure-function engine units are directly testable |

**Model selection:** default to `openai/gpt-oss-120b`, the id Groq names as the successor to the retired `llama-3.3-70b-versatile`. Ranking 20 pre-filtered candidates and writing one-sentence explanations is a modest reasoning task, well within an open mid-size model.

**Model ids are volatile.** Groq retired roughly ten ids during 2026, including `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` (deprecated 2026-06-17, shut down 2026-08-16 on free and developer tiers) — the two ids most tutorials still reference. The id therefore lives in config only, never in code or prose, and must be checked against <https://console.groq.com/docs/deprecations> before a first run. Prefer ids Groq lists as Production; it states that Preview ids are "for evaluation purposes only and should not be used in production environments".

**What the provider choice costs us.** An open model adheres to "respond with JSON only, from this list only" less reliably than a frontier model. The design already anticipates this — the parser's grounding check (§7.4) and the deterministic fallback (§7.5) exist precisely so that imperfect adherence degrades output quality rather than breaking the app — but on Groq those are routine code paths rather than rare safety nets.

---

## 4. Project Structure

```
Restauramt Recommendation Zomato/
├── documents/
│   ├── probelmstatement.txt
│   ├── problemstatement.md
│   └── architecture.md
├── data/
│   └── processed/
│       └── restaurants.parquet        # generated; gitignored
├── scripts/
│   └── ingest.py                      # one-off: builds restaurants.parquet
├── src/
│   ├── config.py                      # Settings: model, tiers, caps, paths
│   ├── models.py                      # UserPreferences, Restaurant, Recommendation
│   ├── data/
│   │   ├── loader.py                  # HF download + Parquet cache accessor
│   │   └── preprocess.py              # cleaning / coercion / dedup / derivation
│   ├── engine/
│   │   ├── filtering.py               # preference → candidate shortlist
│   │   ├── prompt.py                  # candidate set → chat messages
│   │   ├── llm.py                     # Groq client + retry
│   │   ├── parsing.py                 # response → validated Recommendations
│   │   ├── ranking.py                 # deterministic fallback scorer
│   │   └── pipeline.py                # orchestrates the above end to end
│   └── ui/
│       └── app.py                     # Streamlit entry point
├── tests/
│   ├── test_preprocess.py
│   ├── test_filtering.py
│   ├── test_prompt.py
│   └── test_parsing.py
├── .env.example
├── requirements.txt
└── README.md
```

---

## 5. Data Layer

### 5.1 Raw schema (as fetched)

| # | Column | Type | Disposition |
|---|---|---|---|
| 0 | `url` | string | **Dedup key**, then dropped from serving set |
| 1 | `address` | string | Keep (display detail) |
| 2 | `name` | string | Keep |
| 3 | `online_order` | string `"Yes"/"No"` | → bool → `quick service` tag |
| 4 | `book_table` | string `"Yes"/"No"` | → bool → `family-friendly` signal |
| 5 | `rate` | string `"4.1/5"` | → float; **dirty** (see 5.2) |
| 6 | `votes` | int64 | Keep (confidence weight) |
| 7 | `phone` | string | **Drop** — PII, unused |
| 8 | `location` | string | Keep — neighborhood |
| 9 | `rest_type` | string, comma-sep | → list → tags |
| 10 | `dish_liked` | string, comma-sep | → list; **high-value LLM signal** |
| 11 | `cuisines` | string, comma-sep | → list; core filter field |
| 12 | `approx_cost(for two people)` | string `"1,200"` | → float; **dirty** (see 5.2) |
| 13 | `reviews_list` | string | **Drop** — size driver |
| 14 | `menu_item` | string | **Drop** — size driver, mostly `[]` |
| 15 | `listed_in(type)` | string | Aggregated into `service_types` |
| 16 | `listed_in(city)` | string | **Drop** — redundant with `location` |

### 5.2 Data hazards and their handling

These are the specific defects observed in the source data. Each needs explicit handling; none can be assumed away.

1. **`rate` is not numeric.** Values take the form `"4.1/5"`, but also include `"NEW"` (unrated new listings), `"-"` (no rating), and `NaN`. Parse by splitting on `/` and coercing with `errors="coerce"`; the sentinel values become `NaN`. Rows with `NaN` rating are *retained* but excluded whenever a `min_rating` filter is active — they cannot satisfy a rating floor, and silently dropping them at ingestion would discard legitimate new restaurants that other query shapes might surface.

2. **`approx_cost(for two people)` is a string with thousands separators.** `"1,200"` must have commas stripped before float coercion, or every four-figure restaurant parses as `NaN` — which would systematically delete the entire high-budget tier. This is the single highest-impact cleaning step.

3. **Column names are not Python-safe.** Parentheses and spaces make `df.approx_cost(for two people)` impossible and bracket access error-prone. Rename on load to `cost_for_two`, `service_type`, `city_listing`.

4. **Multi-value fields are flat strings.** `cuisines` = `"North Indian, Mughlai, Chinese"`. Split on `,`, strip whitespace, drop empties → list. Cuisine filtering must then match against list membership, not substring-match the raw string (which would let `"Chinese"` falsely match a hypothetical `"Indo-Chinese"` only by luck of substring ordering).

5. **Row-level duplication.** Dedup on `url` as described in §1.2, with `listed_in(type)` collected into `service_types` via a groupby-aggregate before the drop. Strip the `?context=` query string first — the raw url is unique per row and groups nothing. Where two distinct base urls still describe the same address, keep both: their ratings and vote counts differ, and reconciling them would require inventing an authority rule.

6. **Text is multiply mojibaked.** 38 restaurant names and 3 addresses arrive with stacked UTF-8-read-as-Latin-1 round trips: "Café" is stored as `CafÃ\x83Â\x83Ã\x82...Â©`, four corruptions deep. Confirmed present in the source CSV, not introduced by ingestion. Repair by re-encoding Latin-1 and decoding UTF-8 until the string stops changing. The operation is a no-op on clean text and on non-Latin scripts -- both fail the encode or decode step -- so it is safe to run over every row and idempotent across re-ingestion. Left unrepaired, these names reach both the model and the user as garbage.

7. **Yes/No strings are not booleans.** Map explicitly `{"Yes": True, "No": False}`; anything else → `False`. Avoid truthiness on the raw string, since the non-empty `"No"` is truthy in Python — a classic silent inversion of the entire filter.

### 5.3 Cleaning pipeline

`scripts/ingest.py` runs the following, in order, and writes `data/processed/restaurants.parquet`:

```
load_dataset(..., split="train")
  → to_pandas()
  → drop [reviews_list, menu_item, phone, listed_in(city)]
  → rename columns to Python-safe names
  → parse rate   → rating:        float | NaN
  → parse cost   → cost_for_two:  float   (strip "," first)
  → map Yes/No   → online_order, book_table: bool
  → split lists  → cuisines, rest_types, dish_liked: list[str]
  → repair text   → undo mojibake in name, address, and list columns
                    (before dedup: name+address form the fallback identity key)
  → groupby(url).agg(first + service_types=list(service_type))
  → derive budget_tier   (quantile-based; see §5.5)
  → derive tags          (see §5.4)
  → drop url
  → to_parquet(compression="snappy")
```

Ingestion is **offline and idempotent**. `src/data/loader.py` exposes `get_restaurants() -> pd.DataFrame`, which reads the Parquet artifact and raises a clear, actionable error if it is absent (`"run python scripts/ingest.py first"`) rather than triggering a surprise 574 MB download inside a user request.

### 5.4 Derived `tags` — mapping soft preferences to real columns

The problem statement asks for "additional preferences (e.g., family-friendly, quick service)". The dataset has no such columns, so they are **derived** from available signals. This mapping is a documented heuristic, not ground truth, and lives in `config.py` so it can be tuned:

| Tag | Derivation |
|---|---|
| `family-friendly` | `book_table == True` and `rest_type` ∈ {Casual Dining, Family Restaurant, Fine Dining} |
| `quick service` | `rest_type` ∈ {Quick Bites, Takeaway, Delivery, Food Court} or `online_order == True` |
| `fine dining` | `rest_type` contains `Fine Dining` |
| `cafe` | `rest_type` contains `Cafe` |
| `party` | `rest_type` ∈ {Bar, Pub, Club, Lounge, Microbrewery} — all five, because Pub (119 rows) and Microbrewery (50) outnumber Club (6) in this dataset |
| `highly rated` | `rating >= 4.5` and `votes >= 500` |

### 5.5 Budget tiers

`budget_tier` buckets `cost_for_two` (INR, for two people) into `low` / `medium` / `high`. Defaults use **dataset quantiles computed at ingestion** (33rd/66th percentile) rather than hardcoded rupee values, so the tiers stay balanced if the dataset is ever swapped or refreshed. The computed cut points are written into the Parquet metadata and surfaced in the UI as actual rupee ranges, so "medium" is legible to the user rather than opaque. Fixed thresholds can override via config when a specific business definition is required.

---

## 6. Domain Models

A single `pydantic` model set, in `src/models.py`, serves input validation, internal transport, and LLM output parsing.

```python
class UserPreferences(BaseModel):
    location: str | None = None                  # Bangalore neighborhood
    budget: Literal["low", "medium", "high"] | None = None
    cuisine: str | None = None
    min_rating: float = Field(default=0.0, ge=0.0, le=5.0)
    extras: list[str] = Field(default_factory=list)

class Restaurant(BaseModel):
    name: str
    address: str
    location: str
    cuisines: list[str]
    rest_types: list[str]
    dish_liked: list[str]
    service_types: list[str]
    cost_for_two: float
    budget_tier: Literal["low", "medium", "high"]
    rating: float | None
    votes: int
    tags: list[str]

class Recommendation(BaseModel):
    """The LLM's structured output contract."""
    name: str
    cuisine: str
    rating: float | None
    cost_for_two: float
    explanation: str = Field(min_length=1, max_length=400)

class RecommendationResponse(BaseModel):
    summary: str
    recommendations: list[Recommendation] = Field(min_length=1, max_length=5)
```

Every field in `UserPreferences` is optional with a permissive default. The user should be able to ask for "cheap food anywhere" without being forced to pick a cuisine, and the filtering engine treats `None` as "no constraint on this axis".

---

## 7. Application Layer

### 7.1 Filtering engine (`src/engine/filtering.py`)

A pure function over `(DataFrame, UserPreferences) → DataFrame`. No I/O, no global state — the most heavily unit-tested component.

**Matching semantics:**
- *Location* — three stages: case-insensitive exact match, then **block-level prefix expansion**, then `rapidfuzz` above a similarity threshold (handles `"koramangla"` → `Koramangala`).
  - Prefix expansion exists because `location` is block-level: the dataset holds a bare `Koramangala` *and* `Koramangala 1st Block` … `8th Block`. A user asking for "Koramangala" means all nine, so a query that is a whole-word prefix of a neighborhood matches that neighborhood too. Expansion runs one way only — asking for `5th Block` does not return `6th`. Without this the worked example in §7.2 matches a single restaurant.
  - The fuzzy stage uses `fuzz.ratio`, **not** `fuzz.WRatio`. WRatio blends in a partial ratio that scores a short query highly against any longer name containing something like it — which prefix expansion already handles, and which scores `"New York"` at **85.5** against `New BEL Road`, clearing the default threshold of 85. Plain `ratio` scores that pair 50.0 while still clearing real typos (`koramangla` 95.2, `indiranagr` 95.2, `jaynagar` 94.1, `whitefeild` 90.0).
  - Resolution is exposed separately from filtering (`resolve_location`) so the UI can tell **"wrong city"** from **"right city, no matches"**; §9 gives those two different messages, and they would otherwise both arrive as an empty DataFrame.
- *Cuisine* — case-insensitive membership test against the `cuisines` **list**, not substring match on a joined string (see §5.2 hazard 4).
- *Budget* — equality on the derived `budget_tier`. An unpriced restaurant has no tier and is excluded rather than guessed into one.
- *Rating* — `rating >= min_rating`, which excludes `NaN`-rated rows — **except** at `min_rating == 0`, where the filter is skipped entirely. `NaN >= 0.0` is `False` in pandas, so a naive comparison would drop every new restaurant from a query that asked for no floor at all; that is an accident of comparison semantics rather than an intent. Once the user sets any real floor, unrated rows drop out: an unknown rating cannot be shown to clear a bar.
- *Extras* — intersection against derived `tags`, matching on **any** requested tag rather than all. Asking for `family-friendly` *and* `quick service` — which pull in opposite directions in practice — must not require both and return nothing. Extras are also rung 1 of the ladder, so they are the first thing given up.

**The relaxation ladder.** A conjunction of five filters over a Bangalore-only dataset returns zero rows frequently — ask for high-budget Italian in a neighborhood that has none and the naive result is an empty page. Rather than dead-ending, constraints are dropped in a defined order, loosest-value-first, until the candidate count reaches a floor (default 5):

```
0. all constraints
1. drop `extras`            (soft preferences; the LLM can still weigh them)
2. widen budget             (adjacent tiers, both directions)
3. lower min_rating         (0.5 at a time, down to a floor of 3.0)
4. widen location           (neighborhood → all Bangalore)
5. drop cuisine             (last resort — usually the user's firmest intent)
```

Two rungs need a note on how far they go:

- **Budget adjacency is two-directional.** `high` has nothing above it, so a
  high-budget request in a neighborhood that has none could not widen at all
  under an upward-only reading. The cost is that `medium` widens to all three
  tiers and stops discriminating — the honest consequence of sitting in the
  middle of a three-tier scale. The relaxation note always says which tiers are
  in play, so the widening is never silent.
- **The rating rung repeats until it reaches the floor.** A single 0.5 step from
  a 4.8 request would stop at 4.3 and never reach 3.0, so the rung yields one
  step per 0.5 until the floor, then moves on. Each step is listed separately in
  the relaxation notes.

The function returns both the candidates **and** a list of the relaxations applied. This is not merely diagnostic: it is passed into the prompt so the LLM can be honest in its explanations ("no high-end Italian in Indiranagar, so here are strong mid-range options nearby"), and it is shown in the UI. Silently returning results that don't match what was asked for is worse than returning fewer.

**Candidate cap.** The shortlist is truncated to **20** restaurants before prompting, ordered by the §7.5 score, with ties broken by votes then name so that two runs of an identical query hand the model the identical 20. This bounds prompt size and cost, and is the main cost-control lever in the system.

### 7.2 Prompt builder (`src/engine/prompt.py`)

Builds a two-part chat message (`system` + `user`, OpenAI/Groq shape). Design decisions:

- **Candidates as JSON, not prose.** A compact JSON array of the 20 candidates is far more token-efficient than natural-language descriptions and keeps field boundaries unambiguous for the model.
- **Only the fields that matter.** `address` and `service_types` are omitted from the prompt and re-joined after parsing — they inform display, not ranking. Every dropped field is tokens saved on every request.
- **`dish_liked` is included.** It is the single richest signal for *grounded* explanations: "known for its Dum Biryani and lunch buffet" is concrete, verifiable from the data, and far more useful than "highly rated and popular".
- **Grounding constraint stated explicitly.** The model must recommend only from the supplied list. Without this, an LLM asked for Italian in a dataset with few Italian options will happily invent plausible-sounding restaurants.
- **Structured output enforced by schema**, parsed with `RecommendationResponse` — not regex over prose. **Verified against the live API:** `openai/gpt-oss-120b` accepts both `response_format={"type": "json_object"}` and `{"type": "json_schema", ... "strict": true}`, and returned schema-valid, fully-grounded output on real 20-candidate shortlists. The schema stays stated *in the prompt* as well, but as redundancy against a future model swap rather than because this model needs it.

System prompt (abridged):

```
You are a restaurant recommendation assistant for Bangalore.

Rules:
- Recommend ONLY restaurants from the provided candidate list. Never invent a
  restaurant, rating, or cost.
- Rank by fit to the user's stated preferences, not by rating alone. A 4.2-rated
  restaurant matching the requested cuisine and budget beats an unrelated 4.8.
- Treat `votes` as confidence: a 4.9 with 12 votes is weaker evidence than a 4.4
  with 3,000.
- If constraints were relaxed to produce these candidates, say so plainly in the
  summary rather than implying a perfect match.
- Each explanation: 1-2 sentences, specific to THIS restaurant. Cite concrete
  details (dishes it is known for, cost, restaurant type). Never generic filler.
- Respond with valid JSON only, matching the schema given.
```

User prompt (template):

```
Preferences: location=Koramangala, budget=medium, cuisine=Italian,
             min_rating=4.0, extras=[family-friendly]
Relaxations applied: ["widened budget to medium|high"]

Candidates (JSON):
[{"name":"...","cuisines":[...],"rating":4.3,"votes":1820,
  "cost_for_two":900,"budget_tier":"medium","rest_types":[...],
  "dish_liked":[...],"tags":[...]}, ...]

Return the top 5 ranked by fit, as JSON:
{"summary": "...", "recommendations": [{"name","cuisine","rating",
 "cost_for_two","explanation"}]}
```

### 7.3 LLM client (`src/engine/llm.py`)

Thin wrapper over the `groq` SDK (`Groq(api_key=...)`, `client.chat.completions.create`). Responsibilities kept deliberately narrow so the rest of the engine is testable without network access, and named provider-neutrally (`call_llm`) so a later swap touches one module.

- **`gpt-oss` is a reasoning model.** It emits reasoning tokens that count against `max_tokens` but never appear in `content`, so an under-sized budget returns an *empty string* rather than an error — a silent failure that looks like a model fault. Measured on a real 20-candidate request: 757 output tokens at `reasoning_effort="low"`, 1,530 at medium, 2,708 at high. `max_tokens` is 4096 and effort defaults to `low`, which produced output indistinguishable in quality from medium at a third of the tokens.
- Model, `max_tokens`, `reasoning_effort`, and `temperature` from config. **Temperature 0.3** — low enough that the same preferences yield a stable ranking across runs (important for demos and for user trust), high enough that explanations don't read mechanically.
- Retry with exponential backoff on `429` and `5xx` only; **no retry** on `400`-class errors, which indicate a malformed request that retrying cannot fix. On Groq's free tier `429` is routine rather than exceptional, so backoff is a normal-operation path.
- **Backoff honours the server's `retry-after`.** Measured live: a tokens-per-minute overrun on the free tier (8,000 TPM) answers with a 12-second wait. Pure exponential backoff from 0.5s cannot satisfy that inside the attempt budget, so every retry was guaranteed to fail. Beyond an 8-second cap the client fails fast to the deterministic path instead, because blocking a UI request that long is worse than an immediately-returned dataset-ranked answer.
- Hard timeout so a hung API call cannot hang the UI.
- Returns raw text; parsing and validation are a separate concern.

### 7.4 Response parser (`src/engine/parsing.py`)

1. Extract the JSON body (tolerating markdown code fences, which models sometimes emit despite instructions).
2. Validate against `RecommendationResponse`.
3. **Verify grounding:** every returned recommendation must resolve to a candidate. Matching is by the `id` echoed back from the prompt, falling back to a normalized (trimmed, case-folded) `name`. **Names are not unique:** 8 of 30 sampled shortlists contained a repeated name from chain outlets, some sharing a neighbourhood while differing in rating and price, so a name-only join can silently attach one outlet's price and address to another's explanation. Every returned `name` must still exist in the candidate set. Any hallucinated entry is dropped and logged. This check is the actual enforcement of the "only recommend from the list" rule — the prompt requests it, the parser guarantees it.
4. Re-join `address`, `location`, and `service_types` from the candidate DataFrame for display, and **overwrite** `rating` and `cost_for_two` with the authoritative dataset values. The LLM's copies are treated as untrusted; the dataset is the source of truth for every number shown to the user.
5. On validation failure: one corrective retry appending the parse error. If that fails, fall back to §7.5.

### 7.5 Deterministic fallback (`src/engine/ranking.py`)

If the LLM is unavailable or returns unusable output twice, the system still returns results. Ranking uses a **Bayesian-smoothed rating** rather than raw rating, which otherwise lets a single 5.0-with-3-votes outrank a 4.5-with-4,000:

```
score = (v / (v + m)) * R + (m / (v + m)) * C
  where v = votes, R = rating, m = vote prior (default 100),
        C = mean rating across the dataset
```

Explanations in this mode are templated and transparently labelled as non-AI ("Matched on cuisine and budget; rated 4.3 from 1,820 votes"). Degrading to a clearly-labelled weaker result beats an error page — and the same scorer is reused to order the candidate shortlist in §7.1.

---

## 8. Request Flow

```
app start
  └─ get_restaurants()           → Parquet → DataFrame  [cached: st.cache_data]

user submits form
  └─ UserPreferences(**form)                            validation
      └─ filter_candidates(df, prefs)                   → candidates, relaxations
          ├─ 0 results after full ladder ──────────────▶ empty-state message
          └─ build_messages(candidates, prefs, relax)
              └─ call_llm(messages)                     [retry 429/5xx]
                  ├─ ok   → parse_response()            [schema + grounding]
                  │          ├─ ok     → render cards
                  │          └─ fail   → 1 corrective retry → else ↓
                  └─ fail → rank_deterministic()        → render (labelled)
```

Only step 4 (`call_llm`) involves network I/O on the hot path. Everything above it is in-process over a cached DataFrame.

---

## 9. Failure Modes

| Scenario | Handling |
|---|---|
| Parquet artifact missing | Clear error naming the fix: `python scripts/ingest.py` |
| HF download fails during ingest | Surface the error; ingestion is offline, so no user request is affected |
| Zero matches after full relaxation ladder | Empty state naming which constraint is most limiting, with a suggested loosening |
| User requests a non-Bangalore city | Explicit scope message (§1.1), not an empty result |
| `429` / `5xx` from Groq | Exponential backoff, 2 attempts, then deterministic fallback. On Groq's free tier (requests/min, tokens/min *and* tokens/day caps) `429` is an expected steady-state response, not an exception |
| `400` from Groq | No retry (unfixable by repetition); log and fall back |
| Model id retired upstream | Fails every call with an attributable error, distinct from an outage, so the fix (update `MODEL`) is obvious rather than looking like a transient fault |
| `response_format` unsupported by the model | Retry once without it and rely on prompt-level JSON instructions. Support is per-model on Groq; the configured `openai/gpt-oss-120b` does accept it (tested), so this path guards a model swap, not today's default |
| Empty `content` with tokens consumed | Treat as a truncated reasoning model, not an outage: `finish_reason` is `length` and `max_tokens` was exhausted by reasoning tokens. Raise the budget or lower `reasoning_effort` rather than retrying identically |
| `400 json_validate_failed` with an empty `failed_generation` | The **same** exhaustion, in its `response_format` shape: Groq validates server-side, so a model that emits no content before the token limit fails as a 400 rather than returning empty content. Reported as token exhaustion, not as a malformed request |
| `400 json_validate_failed` with a non-empty `failed_generation` | The model's output is in the error body. Salvage it and let the parser's corrective retry work on it, rather than discarding tokens already paid for |
| Malformed / non-JSON LLM output | One corrective retry with the parse error, then fallback |
| LLM invents a restaurant | Dropped by the parser's grounding check (§7.4 step 3) |
| LLM returns wrong rating/cost | Overwritten from the dataset (§7.4 step 4) |
| Rating is `NaN` (`"NEW"` / `"-"`) | Retained in data, excluded whenever `min_rating > 0` |
| Duplicate restaurants in results | Prevented upstream by `url` dedup at ingestion |

---

## 10. Performance and Cost

| Lever | Design |
|---|---|
| 574 MB source | Touched once, offline. Serving reads a few-MB Parquet file. |
| Dataset load | Once per process, memoized via `st.cache_data`. |
| Prompt size | Capped at 20 candidates × ~8 fields ≈ 1.5–2.5k input tokens. |
| Output size | Capped at 5 recommendations; `max_tokens` 4096, which must cover reasoning tokens as well as the JSON. |
| Repeat queries | In-memory cache keyed by a hash of the normalized `UserPreferences`; identical preferences within a session cost nothing. |
| Model choice | `openai/gpt-oss-120b` on Groq; the task does not require a frontier-tier model, and the free tier covers this project's volume. Model id confirmed live against `models.list()`. |
| Measured request cost | A 20-candidate shortlist is ~2,100 input tokens and ~560-760 output tokens at `reasoning_effort="low"`. The 20-candidate cap is what keeps the input side bounded. |
| Rate limits | Groq's free tier caps requests/min, tokens/min and tokens/day. The 20-candidate prompt cap and the repeat-query cache are what keep a demo session inside those caps. |
| Hot-path latency | One LLM round trip. Filtering is a vectorized pandas pass over a few thousand rows. |

---

## 11. Testing Strategy

The engine is deliberately structured so the parts most likely to break are the parts easiest to test. Only `llm.py` requires mocking.

| Module | What is tested |
|---|---|
| `test_preprocess.py` | Each §5.2 hazard explicitly: `"4.1/5"` → `4.1`; `"NEW"`/`"-"` → `NaN`; `"1,200"` → `1200.0`; `"No"` → `False` (not truthy); comma-split produces clean lists; `url` dedup collapses rows and aggregates `service_types` |
| `test_filtering.py` | Each filter in isolation; the relaxation ladder fires in the documented order; relaxations are reported accurately; the 20-candidate cap holds |
| `test_prompt.py` | Candidate JSON contains exactly the intended fields; relaxation notes are included; prompt stays within the token budget |
| `test_parsing.py` | Code-fenced JSON parses; hallucinated names are dropped; dataset values override LLM-supplied numbers; malformed output triggers exactly one retry |
| `test_ranking.py` | Bayesian score ranks a high-vote 4.5 above a 3-vote 5.0 |

A small fixture DataFrame (20–30 hand-built rows reproducing each data hazard) backs the suite — no network, no 574 MB download in CI.

---

## 12. Configuration Reference

`src/config.py`, via `pydantic-settings`. Secrets come from `.env` (gitignored); `.env.example` ships with placeholders.

| Setting | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — (required) | Groq API credential (<https://console.groq.com/keys>) |
| `MODEL` | `openai/gpt-oss-120b` | Groq model id — verify against Groq's deprecations page |
| `TEMPERATURE` | `0.3` | Ranking stability vs. explanation variety |
| `MAX_TOKENS` | `1500` | Output bound |
| `MAX_CANDIDATES` | `20` | Prompt size / cost ceiling |
| `MAX_RECOMMENDATIONS` | `5` | Results shown |
| `MIN_CANDIDATES` | `5` | Relaxation ladder target |
| `VOTE_PRIOR` | `100` | Bayesian smoothing constant `m` |
| `BUDGET_QUANTILES` | `(0.33, 0.66)` | Tier cut points |
| `FUZZY_THRESHOLD` | `85` | `rapidfuzz` location-match floor |
| `PARQUET_PATH` | `data/processed/restaurants.parquet` | Cached artifact |

---

## 13. Build Order

Each milestone is independently verifiable, so problems surface early rather than at integration.

1. **Ingestion** — `scripts/ingest.py` + `preprocess.py`. Verify: Parquet exists, row count is plausible post-dedup, no `NaN` in `cost_for_two` for four-figure restaurants, `budget_tier` distribution is roughly even.
2. **Filtering** — `filtering.py` + tests against the fixture. Verify: known queries return sensible candidate sets; the ladder behaves as documented.
3. **Prompt + LLM + parsing** — end-to-end against one hardcoded preference set, run from a script before any UI exists.
4. **Fallback ranking** — verify the system still returns results with the API key removed.
5. **Streamlit UI** — wire the form and the results view to `pipeline.py`.
6. **Polish** — empty states, relaxation notices, loading indicators, summary line.

---

## 14. Out of Scope

Deliberately excluded from the MVP, recorded so the boundary is explicit:

- Persistence of user history or favorites (needs a datastore).
- Multi-turn refinement ("cheaper than that") — requires conversation state.
- Semantic/embedding search over `reviews_list` — the dropped review text would support this, at significant ingestion and storage cost.
- Cities beyond Bangalore — blocked by the dataset (§1.1), not by the design.
- Authentication and multi-user deployment.
