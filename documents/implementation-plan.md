# Phase-Wise Implementation Plan — AI-Powered Restaurant Recommendation System

Execution plan derived from [architecture.md](architecture.md) and [problemstatement.md](problemstatement.md). Each phase produces a working, independently verifiable artifact — per the architecture's build-order principle (§13) — so defects surface at the phase that caused them, not at final integration.

Phases are sequential; within a phase, tasks marked "parallelizable" have no dependency on each other.

---

## Phase 0 — Project Scaffolding

**Goal:** a running, empty skeleton that later phases fill in. No business logic yet.

| Task | Detail |
|---|---|
| Repo structure | Create `src/`, `scripts/`, `tests/`, `data/processed/` per architecture §4 |
| Dependency management | `requirements.txt`: `datasets`, `pandas`, `pyarrow`, `streamlit`, `groq`, `pydantic`, `pydantic-settings`, `rapidfuzz`, `pytest`, `python-dotenv` |
| Config skeleton | `src/config.py` — `Settings(BaseSettings)` with every field from architecture §12, defaults included |
| Secrets | `.env.example` with `GROQ_API_KEY=` placeholder; add `.env`, `data/processed/`, `__pycache__/` to `.gitignore` |
| Domain models | `src/models.py` — `UserPreferences`, `Restaurant`, `Recommendation`, `RecommendationResponse` exactly as specified in architecture §6 |
| CI sanity | `pytest` runs (even with zero tests) and exits 0 |

**Exit criteria:**
- `python -c "from src.config import Settings; Settings()"` fails loudly if `GROQ_API_KEY` is unset, succeeds once `.env` is populated.
- `from src.models import UserPreferences; UserPreferences()` succeeds with all-default values (every field optional, per architecture §6).

---

## Phase 1 — Data Ingestion

**Goal:** `data/processed/restaurants.parquet` exists, is correct, and is small. This is the architecture's riskiest phase — every hazard in architecture §5.2 must be handled, or every downstream phase inherits silently wrong data.

| Task | Detail | Depends on |
|---|---|---|
| Raw loader | `src/data/loader.py::load_raw()` — `datasets.load_dataset(...)` → `to_pandas()` | Phase 0 |
| Column pruning | Drop `reviews_list`, `menu_item`, `phone`, `listed_in(city)` immediately after load, before any other step touches the DataFrame | Raw loader |
| Column rename | `approx_cost(for two people)` → `cost_for_two`; `listed_in(type)` → `service_type`; strip parens/spaces from all names | Pruning |
| Rating parser | Split `rate` on `/`, coerce left side to float with `errors="coerce"`; verify `"NEW"` and `"-"` → `NaN`, not `0` or a crash | Rename |
| Cost parser | Strip `,` from `cost_for_two` **before** `pd.to_numeric` — architecture flags this as the single highest-impact step | Rename |
| Boolean mapper | `online_order`, `book_table`: explicit `{"Yes": True, "No": False}` map, never raw-string truthiness | Rename |
| List splitters | `cuisines`, `rest_type`, `dish_liked`: split on `,`, strip, drop empty tokens → `list[str]` | Rename |
| Dedup + aggregate | `groupby(url)`: keep first value for all scalar columns, collect `service_type` into `service_types: list[str]` | All parsers above (parallelizable with each other, not with this) |
| Derive `budget_tier` | Compute 33rd/66th percentile of `cost_for_two` at ingestion time (architecture §5.5); bucket into low/medium/high; persist cut points as Parquet file metadata | Cost parser, dedup |
| Derive `tags` | Apply the rules from architecture §5.4 (`family-friendly`, `quick service`, `fine dining`, `cafe`, `party`, `highly rated`) | Boolean mapper, dedup, budget tiers |
| Drop `url` | Remove the dedup key from the serving schema after grouping is done | Dedup |
| Write Parquet | `to_parquet(..., compression="snappy")` to `data/processed/restaurants.parquet` | All above |
| `scripts/ingest.py` | CLI entry point wiring the above into one runnable script with progress logging | All above |

**Exit criteria (automated checks the script itself runs and reports):**
- Output file exists and is on the order of single-digit MB, not hundreds.
- Row count after dedup is materially lower than 51,717 (sanity bound: a restaurant count in the low thousands).
- Zero `NaN` in `cost_for_two` for rows whose raw string had no `,` and was numeric-looking (i.e., the comma-strip didn't accidentally break anything).
- `rate` values `"NEW"` and `"-"` produce `NaN`, not `0.0`.
- `budget_tier` has all three values present and roughly balanced (no tier under ~15% of rows).
- No duplicate `name`+`location` pairs with different `service_types` (confirms dedup aggregation worked rather than silently dropping rows).

---

## Phase 2 — Filtering Engine

**Goal:** `(DataFrame, UserPreferences) → (candidates, relaxations_applied)`, pure and fully unit-tested, no I/O. This is the architecture's "most heavily tested" component (§7.1) — get it right in isolation before anything calls it.

> **No LLM in this phase.** Filtering is deterministic pandas work over the Phase 1 Parquet file: no API key, no network, no provider SDK. The LLM enters at Phase 3 (prompt construction) and Phase 4 (the client call). Keeping Phase 2 provider-free is what lets the whole shortlist path be unit-tested without a key and makes swapping providers a Phase 4-only change.

| Task | Detail |
|---|---|
| Fixture dataset | 20–30 hand-built rows in `tests/fixtures/` reproducing every Phase 1 hazard (a `"NEW"` row, a comma-cost row, a duplicate-url pair, a multi-cuisine row) — this fixture is reused through Phases 2–5 |
| Location matcher | Exact case-insensitive match; `rapidfuzz` fallback above `FUZZY_THRESHOLD` (config, default 85) |
| Cuisine matcher | Membership test against the `cuisines` list column — explicitly **not** substring match on joined text (architecture §5.2 hazard 4) |
| Budget matcher | Equality on `budget_tier` |
| Rating matcher | `rating >= min_rating`; confirm `NaN` rows are excluded whenever `min_rating > 0` |
| Extras matcher | Set intersection against `tags`, treated as soft (never alone eliminates a candidate it would otherwise include) |
| Relaxation ladder | Implement the 5-step order from architecture §7.1 exactly: drop extras → widen budget → lower min_rating (floor 3.0) → widen location → drop cuisine; stop as soon as candidate count ≥ `MIN_CANDIDATES` |
| Candidate cap + ordering | Truncate to `MAX_CANDIDATES` (20), ordered by the Phase 4 Bayesian score (introduces a forward dependency — see note below) |
| `filter_candidates()` | Public function returning `(pd.DataFrame, list[str])` — the DataFrame and a human-readable list of relaxations applied |

> **Note on ordering dependency:** candidate ranking for the cap uses the Bayesian score from Phase 4 (§7.5 in architecture). Implement a minimal version of that scorer here (it's a ~5-line pure function) and promote it to its own module in Phase 4 rather than blocking Phase 2 on Phase 4.

**Exit criteria:**
- `test_filtering.py` passes: each matcher tested in isolation against the fixture; a query engineered to need every rung of the ladder exercises it in the documented order; a query with zero possible matches even after full relaxation returns an empty DataFrame plus the complete relaxation list (not an exception).
- Running a realistic query (e.g., "Koramangala, medium, Italian, 4.0") against the fixture returns a sensible, deduplicated, capped candidate set.

---

## Phase 3 — Prompt Construction

**Goal:** `(candidates, UserPreferences, relaxations) → OpenAI/Groq-shaped message list`, pure, no network call yet.

| Task | Detail |
|---|---|
| System prompt | Encode the five rules from architecture §7.2 verbatim: grounding constraint, fit-over-raw-rating ranking, votes-as-confidence, relaxation honesty, concrete non-generic explanations, strict JSON output |
| Provider-neutral messages | `build_messages()` returns OpenAI/Groq-shaped `[{"role": "system", ...}, {"role": "user", ...}]`. Groq's API is OpenAI-compatible, so the system rules go in a `system` message rather than a separate top-level parameter |
| Keep the JSON instruction in the prompt | State the schema in the prompt as well as passing `response_format`. The configured model accepts `response_format` (tested live, both `json_object` and strict `json_schema`), so this is redundancy against a future model swap rather than a workaround for today's default |
| Candidate serializer | Project each candidate to only the fields the model needs (`name`, `cuisines`, `rating`, `votes`, `cost_for_two`, `budget_tier`, `rest_types`, `dish_liked`, `tags`) — explicitly excluding `address`/`service_types`, which are re-joined post-parse in Phase 4 |
| User message template | Preferences block + relaxations-applied block + candidate JSON + explicit output schema, per architecture §7.2 |
| Token budget guard | Assert serialized prompt stays under a configured ceiling (sanity check against the 20-candidate cap actually bounding size as designed) |
| `build_messages()` | Public function: `(candidates: pd.DataFrame, prefs: UserPreferences, relaxations: list[str]) -> list[dict]` (OpenAI/Groq chat message format). Raises on an empty shortlist rather than asking the model to rank nothing |

**Exit criteria:**
- `test_prompt.py` passes: serialized candidate JSON contains exactly the intended field set (regression test against accidental field leakage, e.g. if someone later adds `address` back into the serializer); relaxation notes appear verbatim when present and are absent when the ladder wasn't triggered; prompt size stays within budget for a full 20-candidate shortlist.
- Manual inspection: print one fully-built prompt for a realistic query and confirm it reads as architecture §7.2's example.

---

## Phase 4 — LLM Client, Response Parsing, and Fallback Ranking

**Goal:** the full recommendation path works end-to-end from the command line, before any UI exists — per architecture §13 build-order step 3.

**Provider: Groq.** Groq serves open models (the `openai/gpt-oss-*` family and others) over an OpenAI-compatible API via the `groq` Python SDK. Two properties of that choice shape the tasks below, and neither is cosmetic:

- **Model ids churn.** Groq retired roughly ten model ids during 2026, including `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` (deprecated 2026-06-17, shut down 2026-08-16 on free and developer tiers) — the two ids most tutorials still use. **Verify the id against <https://console.groq.com/docs/deprecations> before the first call**, and never hardcode it outside config.
- **Structured output works, and was verified.** `openai/gpt-oss-120b` accepts both `response_format={"type": "json_object"}` and strict `json_schema`, and returned schema-valid, 5-of-5 grounded recommendations on real 20-candidate shortlists for two different queries. The corrective retry and grounding check stay in — they cost little and guard a model swap — but they are safety nets here, not the primary contract.
- **It is a reasoning model, and that is the real trap.** Reasoning tokens count against `max_tokens` but never appear in `content`, so too small a budget returns an **empty string with `finish_reason="length"`**, not an error. This is the one failure mode most likely to be misdiagnosed as an outage or a bad prompt.

| Task | Detail | Depends on |
|---|---|---|
| LLM client | `src/engine/llm.py::call_llm(messages)` — wraps the `groq` SDK (`Groq(api_key=...)`, `client.chat.completions.create`); model/temperature/max_tokens from config; hard timeout. Name it provider-neutrally so a later swap touches one module | Phase 0 config |
| Model id verification | Confirm the configured id is listed as Production (not Preview, which Groq says is "for evaluation purposes only") and not deprecated. A retired id returns an error on every call, so catch it here rather than in the UI | — |
| Retry policy | Exponential backoff on `429` and `5xx`; no retry on other `4xx`. Groq's free tier enforces requests/min, tokens/min and tokens/day limits, so `429` is an expected steady-state response, not an exceptional one — this path will fire in normal use | LLM client |
| Structured output | Pass `response_format`; the configured model supports it. Keep a fallback to a plain call for an unsupported id after a model swap | Model id verification |
| Empty-response guard | Treat empty `content` with `finish_reason="length"` as reasoning-token exhaustion, not an outage. Raise `max_tokens` or lower `reasoning_effort`; never retry the identical request, which will fail identically | LLM client |
| JSON extraction | Tolerate markdown code fences around the JSON body | — |
| Schema validation | Parse into `RecommendationResponse` (Phase 0 model); on `ValidationError`, one corrective retry appending the error text to the conversation | JSON extraction |
| Grounding check | Every `name` in the parsed response must exist in the candidate set passed to Phase 3; drop and log any that don't | Schema validation |
| Value overwrite | Replace the LLM's `rating`/`cost_for_two` with the authoritative values from the candidate DataFrame; re-join `address`, `location`, `service_types` for display | Grounding check |
| `parse_response()` | Public function implementing the above four steps in order, per architecture §7.4 | All above |
| Bayesian scorer | `src/engine/ranking.py` — promote the minimal Phase 2 version to the full formula in architecture §7.5 (`VOTE_PRIOR`, dataset-mean `C`) | Phase 1 data (for `C`) |
| Fallback path | `rank_deterministic()` — same scorer, templated non-AI-labelled explanations, invoked when `call_llm` fails twice or `parse_response` fails twice. Expect this to trigger more often on Groq's free tier than it would on a paid frontier endpoint, so it is a routine code path, not a rarity | Bayesian scorer |
| Pipeline orchestrator | `src/engine/pipeline.py::get_recommendations(prefs, df)` — wires filter → prompt → LLM → parse → (fallback on failure), matching the flow diagram in architecture §8 | All above |
| Smoke script | A throwaway script (not committed, or `scripts/smoke.py`) calling `get_recommendations()` with one hardcoded `UserPreferences` and printing the result | Pipeline orchestrator |

**Exit criteria:**
- Smoke script run with a valid API key returns 1–5 grounded recommendations with specific, non-generic explanations for a realistic query.
- Smoke script run with `GROQ_API_KEY` removed/invalid still returns results, visibly labelled as non-AI fallback (verifies architecture §13 build-order step 4 without waiting for a separate phase).
- Smoke script run against a **deprecated** model id fails with a clear, attributable error rather than silently falling back, so a dead id is distinguishable from an outage.
- `test_parsing.py` passes: code-fenced JSON parses; a response naming a restaurant not in the candidate set has that entry dropped; LLM-supplied rating/cost are overwritten by dataset values; a malformed response triggers exactly one retry, not an infinite loop.
- `test_ranking.py` passes: a high-vote 4.5 outranks a 3-vote 5.0 under the Bayesian score.

---

## Phase 5 — Streamlit UI

**Goal:** the form-to-results experience a user actually interacts with, wired to the Phase 4 pipeline with no new business logic in the UI layer.

| Task | Detail |
|---|---|
| Data caching | `@st.cache_data` wrapper around `get_restaurants()` so the Parquet file loads once per process |
| Preference form | Neighborhood select (populated from distinct `location` values), budget select, cuisine input/select, rating slider (0.0–5.0), extras multiselect — matches architecture §2 presentation layer |
| Non-Bangalore guard | If a user-entered location isn't in the dataset's neighborhood list at all (not just a fuzzy-match miss), show the explicit scope message from architecture §1.1 instead of running the pipeline |
| Submit handling | Build `UserPreferences` from form state, call `pipeline.get_recommendations()`, handle the empty-after-full-relaxation case per architecture §9 |
| Results cards | Per recommendation: name, cuisine, rating, cost, AI explanation — per problem statement §"Output Display" |
| Relaxation notice | If relaxations were applied, surface them above the results (architecture §7.1 — "silently returning results that don't match what was asked for is worse than returning fewer") |
| Summary line | Render the LLM's `summary` field above the card list |
| Loading state | Spinner during the LLM call so the UI doesn't appear frozen |
| Fallback labelling | Visually distinguish fallback-mode results (e.g., a badge) so users aren't misled into thinking a templated explanation is AI-generated |

**Exit criteria:**
- Manual run through `streamlit run src/ui/app.py`: golden path (a query with plenty of matches) renders correctly; a query requiring relaxation shows the notice; a query with zero results even after relaxation shows a helpful empty state; a non-Bangalore location shows the scope message; disabling the API key still produces a usable (labelled) result.

---

## Phase 6 — Polish and Hardening

**Goal:** close remaining gaps between "it works" and "it's reliable," without expanding scope beyond architecture §14.

| Task | Detail |
|---|---|
| In-memory response cache | Hash normalized `UserPreferences`; skip the LLM call entirely for a repeat query within the session (architecture §10 cost lever) |
| README | Setup steps: clone, `pip install -r requirements.txt`, copy `.env.example` → `.env` and fill in the key, run `python scripts/ingest.py`, run `streamlit run src/ui/app.py` |
| Full test suite pass | `pytest` green across `test_preprocess.py`, `test_filtering.py`, `test_prompt.py`, `test_parsing.py`, `test_ranking.py` |
| Logging | Structured logging around ingestion stats, relaxation events, grounding drops, and fallback triggers — these are exactly the failure modes architecture §9 catalogs, so they should be observable, not just handled |
| Edge-case pass | Explicitly re-test every row in architecture §9's failure-mode table by forcing the condition (delete the Parquet file, revoke the API key, request a zero-match combination, request a non-Bangalore city) |

**Exit criteria:**
- Every row in architecture §9 has been manually triggered at least once and behaves as documented.
- `README.md` alone is sufficient for a fresh clone to reach a running app.

---

## Dependency Summary

```
Phase 0 (scaffolding)
   └─▶ Phase 1 (ingestion) ──────────────┐
         └─▶ Phase 2 (filtering) ──┐      │
               └─▶ Phase 3 (prompt) ─┐    │
                     └─▶ Phase 4 (LLM + parsing + fallback) ◀──┘  [needs Phase 1's data for Bayesian mean]
                           └─▶ Phase 5 (UI)
                                 └─▶ Phase 6 (polish)
```

Phases 2 and 3 are logic-only and can be developed against the Phase 2 fixture before Phase 1's real ingestion finishes, if parallel work is useful — the fixture, not the live Parquet file, is their actual dependency.

## Explicitly Deferred

Matches architecture §14 — not scheduled in any phase above: persistence/favorites, multi-turn conversational refinement, embedding search over review text, non-Bangalore coverage, authentication/multi-user deployment.
