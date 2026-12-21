# Edge Cases and Corner Scenarios — AI-Powered Restaurant Recommendation System

Catalog of edge cases for every phase in [implementation-plan.md](implementation-plan.md), grounded in the concrete data hazards and failure modes already identified in [architecture.md](architecture.md) (§5.2, §9). Each entry states the scenario, the expected behavior, and why it matters — so a case can be turned directly into a test assertion rather than re-derived later.

Organized by phase so each can be checked off against that phase's exit criteria.

---

## Phase 0 — Project Scaffolding

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 0.1 | `.env` missing entirely | `Settings()` raises a clear validation error naming `GROQ_API_KEY`, not a generic `KeyError` or `None`-propagation downstream | A silent `None` key reaches the Groq SDK and fails deep inside Phase 4 with a confusing stack trace |
| 0.2 | `.env` present but `GROQ_API_KEY=` (empty value) | Same validation failure as missing — empty string must not pass as "set" | Empty-string truthiness bugs are common; `if api_key:` catches this, `if api_key is not None:` does not |
| 0.3 | `UserPreferences()` with zero fields supplied | Succeeds; every field is `None`/default — "cheap food anywhere" must be a legal, fully-unconstrained query | Architecture §6 explicitly requires this; a required-field default would make the simplest possible query impossible |
| 0.4 | `min_rating` supplied as `5.1` or `-1` | `pydantic` rejects at the `ge=0.0, le=5.0` boundary before reaching the filtering engine | Out-of-range input should fail at the model boundary, not propagate into a filter that silently matches nothing or everything |
| 0.5 | `.gitignore` omission | `data/processed/*.parquet` and `.env` must never be committed; verify with `git status` after first ingestion run | Committing the Parquet file bloats the repo with a generated artifact; committing `.env` leaks the API key |

---

## Phase 1 — Data Ingestion

### Rating field (`rate`)

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 1.1 | `rate = "NEW"` | → `NaN`, not `0.0` and not a parse crash | A `0.0` would make new restaurants look terrible rather than unrated; architecture §5.2 flags this explicitly |
| 1.2 | `rate = "-"` | → `NaN` | Same failure mode as 1.1 via a different sentinel |
| 1.3 | `rate` is a true `NaN` (missing cell) in the source CSV | → `NaN`, survives the split-on-`/` step without raising | `"nan".split("/")` behaves differently from a float `NaN` passed through `.str` accessor — must confirm pandas handles this via vectorized ops, not a per-row Python loop that would crash |
| 1.4 | `rate = "4.1 /5"` or `"4.1/ 5"` (stray whitespace) | Parses to `4.1` — whitespace stripped before/around the split | Real-world CSV exports frequently have inconsistent spacing |
| 1.5 | `rate = "5/5"` or `"0/5"` | Parses to exact `5.0` / `0.0` — boundary values must not be mistaken for sentinels | A naive "zero means missing" heuristic would wrongly null out a genuine 0.0 |

### Cost field (`approx_cost(for two people)`)

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 1.6 | `cost = "1,200"` | Strip comma → `1200.0` | The headline hazard from architecture §5.2 — missing this silently nulls the entire high-budget tier |
| 1.7 | `cost = "1,20,000"` (Indian digit grouping, if present) | Strip **all** commas, not just the first — a regex/`replace(",", "")` that only removes one occurrence is a latent bug | Indian-locale CSVs sometimes use lakh-style grouping (`1,20,000` = 120,000); a single-replace leaves a malformed number |
| 1.8 | `cost` is empty string or `NaN` | → `NaN`, row retained; excluded only when a budget filter is actively applied | A restaurant with unknown cost shouldn't vanish from the dataset, only from budget-constrained queries |
| 1.9 | `cost = "500"` (no comma, single restaurant's cost under 1000) | Parses directly to `500.0` without the comma-strip step breaking anything | Regression check: the comma-strip fix (1.6) must be a no-op on inputs that don't need it |

### Boolean fields (`online_order`, `book_table`)

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 1.10 | Value is exactly `"No"` | Maps to `False` via explicit dict lookup | `bool("No")` is `True` in Python — architecture §5.2 calls this out as a classic silent inversion; this is the single most dangerous one-line bug in the whole pipeline |
| 1.11 | Value is `"yes"` / `"NO"` (case variation) | Either normalize case before mapping, or confirm the source is consistently capitalized and document the assumption; do not let an unrecognized case silently fall through to a wrong default | An untested case-sensitivity assumption fails quietly on a data refresh |
| 1.12 | Value is missing/`NaN` | Maps to `False` by the architecture's stated rule ("anything else → False"), not left as `NaN` propagating into downstream boolean logic | A `NaN` in a boolean column breaks `&`/`|` filter composition later |

### Multi-value list fields (`cuisines`, `rest_type`, `dish_liked`)

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 1.13 | `cuisines = "North Indian, Mughlai, Chinese"` | → `["North Indian", "Mughlai", "Chinese"]`, no leading/trailing whitespace on any element | Unstripped elements (`" Mughlai"`) fail exact/membership matches in Phase 2 silently |
| 1.14 | `cuisines = "Chinese"` (single value, no comma) | → `["Chinese"]`, not a list of individual characters (`list("Chinese")`) — confirms the split logic is comma-based, not a blind `list()` cast | An easy off-by-one in implementation; worth a dedicated test |
| 1.15 | `cuisines = ""` or `NaN` | → `[]`, not `[""]` or `[nan]` | A stray empty-string element would make every cuisine-membership check against it spuriously pass or fail depending on implementation |
| 1.16 | `cuisines = "North Indian,,Chinese"` (double comma / trailing comma artifact) | Empty tokens dropped → `["North Indian", "Chinese"]` | Malformed source rows exist in real scraped datasets; the split must filter falsy tokens |
| 1.17 | `dish_liked` contains a comma *within* a dish name (unlikely but possible, e.g. `"Chicken, Fried"` meant as one dish) | Accepted limitation: the naive comma-split cannot distinguish this from two dishes; document it rather than attempt a fix, since `dish_liked` is display/prompt context only and never a filter key | Spending engineering effort on a field that never drives filtering decisions is a bad trade — note it, don't fix it |

### Deduplication (`url` / row-level duplication)

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 1.18 | Same `url` appears under `listed_in(type)` = `Buffet` and `Dining` | Collapses to one row; `service_types = ["Buffet", "Dining"]` | Core correctness requirement from architecture §1.2 — without this, the same restaurant can appear twice in one recommendation list |
| 1.18a | Two rows for the same restaurant whose urls differ only by the `?context=<base64>` tracking token | Query string stripped before grouping, so they collapse | **Confirmed in the real data:** all 51,717 raw urls are distinct because of this token. Without the strip, dedup silently collapses nothing and passes through 51,717 "restaurants" — the row-count check is the only thing that catches it |
| 1.18b | Two *different* base urls describing the same name + location + address, with different ratings and vote counts | Both kept as distinct rows | **Confirmed in the real data** (~0.1% of rows, e.g. David's Kitchen at 3.5/12 votes and 3.6/14 votes). These are Zomato's own double-listings; merging them means choosing which rating is true, which 1.20 rules out. An exit check asserting zero same-address duplicates is therefore wrong and will fail on good data |
| 1.19 | Two *different* restaurants happen to share identical `name` and `location` (common chain, e.g. two "Truffles" outlets) but different `url` | Treated as distinct restaurants — dedup key is `url`, never `name`+`location` | Using name+location as the key would wrongly merge genuinely different branches of a chain |
| 1.20 | A restaurant's row has conflicting scalar values across its duplicate rows (e.g., `rating` recorded as `4.1` in one row and `4.2` in another, due to a scrape-time update) | `groupby(url)` "keep first" is a documented, deliberate choice — not an attempt to reconcile conflicts | Must be a conscious decision, not an accidental artifact of `.agg()` defaults; worth a one-line comment in code since it's a real data-quality tradeoff |
| 1.21 | `url` itself is null for some row (malformed scrape) | Excluded from dedup grouping or assigned a synthetic fallback key (e.g., `name`+`address`) so it isn't silently dropped by `groupby` skipping `NaN` groups | `pandas.groupby` drops `NaN` keys by default — a null `url` would make that restaurant vanish entirely, not just fail to dedup |

### Derived fields (`budget_tier`, `tags`)

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 1.22 | All `cost_for_two` values happen to be identical (degenerate dataset) | Quantile-based tiering degenerates gracefully (e.g., all rows fall into one tier) rather than raising a divide-by-zero or producing `NaN` tiers | Defensive check for a pathological but possible input shape |
| 1.23 | A row's `cost_for_two` is `NaN` | `budget_tier` for that row is also `NaN`/unset, not forced into a default tier | A restaurant with unknown cost must never silently claim "low budget" — that misleads a budget-constrained query |
| 1.24 | `rest_type` list is empty (`[]`) for a row | `tags` derivation (e.g., `family-friendly`, `quick service`) evaluates to no match rather than raising on an empty-list membership check | Must confirm the tag rules degrade to "no tags" safely, not crash on `[] in {...}` style logic |
| 1.25 | A restaurant qualifies for every tag simultaneously (e.g., high rating + book_table + quick-bite type) | All applicable tags are included in the list — tags are non-exclusive | A single-tag assumption anywhere downstream would silently drop legitimate matches |

### Output artifact

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 1.26 | `scripts/ingest.py` run twice in a row | Second run overwrites the Parquet file deterministically with identical content (idempotent) — no accumulation, no append | Architecture §5.3 requires idempotency; a non-idempotent ingestion would double-count on every re-run |
| 1.27 | Ingestion run with no network access (HF download fails) | Fails loudly with an actionable message; does **not** fall back to a stale/partial Parquet file silently | A silent fallback to old data during a refresh would mask a real connectivity problem as "it worked" |
| 1.28 | Hugging Face dataset schema changes upstream (a column renamed/removed in a future version) | Ingestion fails fast at the rename step with a clear "expected column X not found" error, not a downstream `KeyError` three steps later | Pins the failure to its actual cause instead of surfacing confusingly far from the source |

---

## Phase 2 — Filtering Engine

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 2.1 | `UserPreferences` with every field `None`/default | Filtering is a no-op; full dataset (capped at `MAX_CANDIDATES`) becomes the candidate set | Must not treat "no preference" as "no match" |
| 2.2 | `location = "Koramangla"` (misspelled) | `rapidfuzz` resolves to `Koramangala` above `FUZZY_THRESHOLD` | Core UX requirement; architecture §7.1 names this exact example |
| 2.3 | `location` string with mismatched case (`"koramangala"`, `"KORAMANGALA"`) | Exact case-insensitive match succeeds without needing the fuzzy fallback at all | Case-insensitivity should be the first check, not a side effect of fuzzy matching tolerance |
| 2.4 | `location` is real-world but nonsensical for this dataset (e.g., `"Mumbai"`, `"Delhi"`) | No neighborhood match, fuzzy match also fails (below threshold against every Bangalore neighborhood) → surfaces as the Phase 5 "Bangalore only" scope message, not a silent empty-after-relaxation result | Must distinguish "wrong city" from "right city, no matches" — they need different user-facing messages (architecture §9) |
| 2.5 | `location` is gibberish (e.g., `"xyzzy123"`) | Same as 2.4 — fuzzy match score falls below threshold, handled as no-match rather than a low-confidence false positive | A too-permissive fuzzy threshold risks matching garbage input to an arbitrary real neighborhood. **Found in practice:** `"New York"` scores 85.5 against `New BEL Road` under `fuzz.WRatio`, clearing the default threshold of 85. The engine uses `fuzz.ratio` (same pair: 50.0) for exactly this reason — see architecture §7.1 |
| 2.6 | `cuisine = "chinese"` vs. dataset value `"Chinese"` | Case-insensitive list membership succeeds | Same class of bug as 2.3, different field |
| 2.7 | `cuisine = "Indo-Chinese"` against a restaurant whose `cuisines` list contains both `"Indian"` and `"Chinese"` as separate elements but not `"Indo-Chinese"` as a single token | Does **not** match — list-membership semantics (architecture §5.2 hazard 4) deliberately reject this rather than falling back to substring matching, which would also wrongly match unrelated compounds | This is the exact failure mode architecture explicitly designed list-membership matching to avoid; must be covered by a regression test, not just designed around |
| 2.8 | `cuisine` requested matches zero restaurants in the entire dataset (not just the filtered location) | Relaxation ladder exhausts fully (cuisine is dropped last); if still empty even dataset-wide, returns empty candidates + full relaxation list | Distinguishes "no restaurants of this cuisine exist anywhere" from "none in this neighborhood" — both end in empty results but for different reasons worth surfacing |
| 2.9 | `budget = "high"` in a neighborhood where every restaurant is tiered `"low"`/`"medium"` | Ladder widens budget to adjacent tier (`medium`) before trying other relaxations, per the documented order | Confirms the ladder's fixed step order, not an arbitrary/random relaxation choice |
| 2.10 | `min_rating = 4.8` (very high) | Likely triggers the rating-relax step (floored at 3.0); if the floor is reached and still empty, cuisine/location relax further down the ladder | Validates the floor actually stops the ladder from relaxing below a sensible minimum rather than eventually accepting 0-star matches |
| 2.11 | `min_rating = 0.0` (user didn't ask for a floor) | Includes `NaN`-rated (new/unrated) restaurants in candidates, since `rating >= 0.0` would normally pass — but `NaN` comparisons are always `False` in pandas, so confirm whether unrated restaurants should be explicitly included here or remain excluded by `NaN`'s comparison semantics; **Decided:** `min_rating == 0` skips the rating filter entirely, so unrated restaurants stay in — "no floor" means no floor. Any floor above 0 excludes them, since an unknown rating cannot be shown to clear a bar the user set | `min_rating=0` is the one case where "no floor" and "allow unrated" could reasonably mean the same thing to a user, yet `NaN` comparisons silently say otherwise — worth an explicit test either way |
| 2.12 | `extras = ["family-friendly", "quick service"]` — two tags that are nearly mutually exclusive in practice (family dining vs. takeaway) | Soft-match semantics mean restaurants matching *either* or *neither* can still appear — extras never hard-eliminate (architecture §7.1) | Confirms "soft" is actually soft in the implementation, not accidentally implemented as a hard AND filter |
| 2.13 | `extras` contains a tag that doesn't exist in the derived tag vocabulary at all (e.g., user-supplied free text `"vegan"` when no such tag is derived) | Unknown tag is simply never matched — treated as a soft preference nobody satisfies, not an error | The UI should constrain `extras` to known tags (Phase 5), but the filtering engine itself must not crash on an unrecognized value, since it's a defense-in-depth boundary |
| 2.14 | Relaxation ladder reaches the final step (drop cuisine) and candidate count is still below `MIN_CANDIDATES`, but above zero | Returns whatever is available (fewer than the floor) rather than looping indefinitely or erroring — the floor is a target, not a guarantee | Must not be mistaken for a bug when a genuinely sparse neighborhood returns 2 results instead of 5 |
| 2.15 | Relaxation ladder reaches the final step and candidate count is exactly zero | Returns an empty DataFrame + the complete relaxation list, not an exception | This is the one combination that must route cleanly to Phase 5's empty-state UI |
| 2.16 | More than `MAX_CANDIDATES` restaurants match *before* any relaxation is needed (common for an unconstrained or lightly constrained query) | Truncated to 20 via the Bayesian-score ordering — the relaxation ladder never engages, since relaxation only fires on too few, not too many | Confirms the cap and the ladder are independent mechanisms that don't interfere with each other |
| 2.17 | Multiple restaurants tie exactly on the Bayesian score at the truncation boundary | Tie-breaking is deterministic (e.g., stable sort preserving a secondary key such as `name`) — two runs of the identical query must return the identical 20, not a different arbitrary subset each time | Non-determinism here would make the LLM's ranking look inconsistent across identical requests, undermining user trust (architecture §7.3 flags determinism as a design goal) |

---

## Phase 3 — Prompt Construction

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 3.1 | A candidate's `dish_liked` list is empty | Serializes as `[]` in the prompt JSON, not omitted or rendered as `null`/a crash | The LLM should see "no known favorite dishes" as information, distinct from a missing field |
| 3.2 | A restaurant `name` contains characters that need JSON escaping (quotes, backslashes — plausible in real restaurant names, e.g. `Mom's Kitchen`) | Serialized via a real JSON encoder (`json.dumps`), never hand-built string interpolation, so escaping is automatic and correct | Hand-rolled prompt string building is the classic source of broken JSON from a single apostrophe |
| 3.3 | A restaurant `name` or `dish_liked` entry contains non-ASCII / Unicode characters (e.g., regional script in a dish name) | Passes through intact; JSON encoding uses `ensure_ascii=False` or the model handles escaped Unicode transparently — verify the round trip doesn't mangle the name before it's shown back to the user | Bangalore restaurant data plausibly includes non-English dish/restaurant names. **Found in practice:** 38 names and 3 addresses arrive multiply mojibaked from the source CSV ("Café" four corruptions deep). Repaired at ingestion — see architecture §5.2 hazard 6 — and the prompt serializes with `ensure_ascii=False` so the repaired text reaches the model intact |
| 3.4 | Exactly zero candidates reach the prompt builder (filtering returned empty even before relaxation exhaustion was expected) | `build_messages()` is never called in this case — Phase 2/pipeline short-circuits to the empty-state path before prompt construction; if it *is* called, it must not silently produce a prompt asking the LLM to rank nothing | Defines a clear contract boundary: prompt building assumes at least one candidate exists |
| 3.5 | Exactly one candidate reaches the prompt builder (relaxation ladder stopped at the `MIN_CANDIDATES` floor with a sparse result) | Prompt still asks for "up to 5, ranked" — the LLM naturally returns just the one; schema's `min_length=1` on `recommendations` accommodates this | Must not assume the candidate set always has enough to fill 5 slots |
| 3.6 | `relaxations` list is empty (no ladder steps were needed) | The "Relaxations applied" block is omitted from the prompt entirely, not rendered as an empty list or empty string | An empty-but-present relaxation section risks the LLM inventing a caveat that didn't happen ("some constraints were relaxed" when none were) |
| 3.7 | User supplied `cuisine` as a long free-text phrase (e.g., "something spicy and Indian please") rather than a single cuisine word | Prompt includes it verbatim as the stated preference; the LLM is expected to interpret it against the candidate `cuisines` lists, since upstream filtering in Phase 2 already handled the structured matching — the prompt's job is ranking/explaining, not re-filtering | Clarifies the division of labor: freeform intent nuance is an LLM-ranking concern, not a filtering-engine concern |
| 3.8 | Token budget guard trips because a pathological candidate has an extremely long `dish_liked` or `rest_types` list | Guard either truncates the offending field per-candidate or fails the budget assertion loudly in testing, rather than silently sending an oversized prompt that risks a truncated/failed API response | A single malformed row from Phase 1 shouldn't be able to blow the cost/latency budget for every request that happens to include it |

---

## Phase 4 — LLM Client, Response Parsing, and Fallback Ranking

### LLM client / network behavior

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 4.1 | API returns `429` (rate limited) | Backoff retry up to the configured attempt limit, honouring the server's `retry-after` and failing fast past an 8s cap | Architecture §7.3 — transient and worth retrying. **Found live:** the free tier's 8,000 TPM limit answers with a 12s wait, which pure exponential backoff from 0.5s can never satisfy — the retry path was decorative until it read the header |
| 4.2 | API returns `500`/`503` | Same backoff-retry path as `429` | Transient server-side failure, also worth retrying |
| 4.3 | API returns `400` (e.g., malformed request from a bug in prompt construction) | **No retry** — fails immediately to the fallback path; retrying a deterministic client error just wastes latency and masks the real bug | Architecture §7.3 explicitly separates retryable from non-retryable error classes |
| 4.4 | API returns `401`/`403` (invalid/revoked key) | No retry; surfaces distinctly from a generic failure if possible (so Phase 5/6 logging can tell "bad key" apart from "bad request") — still ultimately routes to the fallback path for the user-facing result | An expired key should be loud in logs even though the user still gets a usable (fallback) result |
| 4.5 | Request hits the hard timeout (API hangs) | Treated as a failure, same retry/backoff policy as a `5xx`, then falls back | Must not hang the Streamlit UI indefinitely |
| 4.6 | Both retry attempts are exhausted | Falls through to `rank_deterministic()` cleanly — no exception escapes to the caller | The pipeline's contract is "always returns something," per architecture §9 |
| 4.7 | The API responds successfully but with an empty message body | Treated as a parse failure (empty string is not valid JSON), triggers the corrective retry | An edge case distinct from a network-level failure — the call "succeeded" but produced nothing usable |
| 4.7a | The configured `MODEL` id has been retired upstream | Every call fails with an attributable "model not found"-class error, surfaced distinctly from an outage rather than quietly routing to the fallback | Groq retired ~10 ids during 2026, including the `llama-3.3-70b-*` and `llama-3.1-8b-*` ids most examples use. A dead id looks exactly like a persistent outage unless the error is reported for what it is |
| 4.7b | The model rejects `response_format` as unsupported | Retry once without the parameter, then rely on prompt-level JSON instructions plus the parser | Support is per-model on Groq. **Tested:** the configured `openai/gpt-oss-120b` accepts both `json_object` and strict `json_schema`, so this guards a future model swap rather than today's default |
| 4.7d | The call returns an **empty** `content` string with tokens billed and `finish_reason="length"` | Recognise it as reasoning-token exhaustion: raise `max_tokens` or lower `reasoning_effort`, and never retry the identical request | `gpt-oss` reasoning tokens count against `max_tokens` but never appear in `content`. The first live test of this project hit exactly this at `max_tokens=16` and it presented as a model returning nothing rather than as an error — the most misdiagnosable failure in the stack |
| 4.7c | The model returns valid JSON that ignores the "only from this list" rule | Caught by the grounding check (4.12), not by the schema | Open models adhere less reliably than a frontier model, so this fires more often on Groq — the check is a routine filter here, not a rare backstop |

### Response parsing

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 4.8 | Response wrapped in a markdown code fence (` ```json ... ``` `) | Stripped before `json.loads`, despite the system prompt instructing against this | Models frequently add fences regardless of instructions; architecture §7.4 names this explicitly |
| 4.9 | Response is valid JSON but doesn't match `RecommendationResponse` (e.g., missing `summary`, or `recommendations` is an empty list) | `ValidationError` → one corrective retry with the error appended; if the retry also fails validation, falls back | `recommendations` has `min_length=1` — an empty list is a validation failure, not a degenerate-but-valid response |
| 4.10 | Response contains more than 5 recommendations despite the instruction | `max_length=5` on the schema rejects it as a validation error, triggering the corrective retry rather than silently truncating | Silent truncation would hide a prompt-adherence problem instead of surfacing it |
| 4.11 | Response recommends a restaurant whose `name` string matches a candidate except for trailing whitespace or case difference | Grounding check (architecture §7.4 step 3) must normalize (trim/casefold) before comparing, or this gets wrongly dropped as a "hallucination" when it's actually a legitimate match with cosmetic drift | A too-strict grounding check creates false-positive drops of real recommendations |
| 4.11a | Two candidates in one shortlist share a `name` (chain outlets) | Grounding and value-overwrite resolve by the `id` echoed from the prompt, not the name; a name-only match logs a warning and takes the highest-ranked | **Found in practice:** 8 of 30 sampled shortlists contained a repeated name, some in the same neighbourhood differing in rating and price (Biriyani Mane, Jayanagar: 3.8 at Rs400 and 3.7 at Rs700). Joining by name alone shows the user one outlet's price beside another's explanation |
| 4.12 | Response recommends a restaurant that genuinely isn't in the candidate set (true hallucination) | Dropped and logged; if this empties the recommendation list entirely, falls back to deterministic ranking rather than returning zero results | The grounding check must have a defined behavior for "all recommendations were hallucinated," not just "most were fine, drop a few" |
| 4.13 | LLM returns a `rating` or `cost_for_two` value that differs from the dataset's authoritative value for that restaurant | Overwritten silently with the dataset value (architecture §7.4 step 4) — the discrepancy itself is not surfaced to the user, since the dataset is defined as ground truth | Confirms the overwrite is unconditional, not "only overwrite if it looks wrong," which would require its own fragile heuristic |
| 4.14 | LLM's `explanation` field is generic filler despite the prompt's explicit instruction against it (e.g., "Great food and good ratings!") | Not currently caught by any automated check — this is a known gap; record it rather than pretend the schema enforces explanation *quality*, only explanation *presence* (`min_length=1`) | Being honest about what the schema can and can't guarantee prevents false confidence; a future content-quality check (e.g., penalize generic phrases) is a reasonable follow-up, not an MVP requirement |
| 4.15 | The corrective retry *also* fails schema validation | Falls back to `rank_deterministic()` — the retry budget is exactly one corrective attempt, never an unbounded loop | Architecture §13 build-order step 4 is specifically about proving this path terminates |

### Fallback ranking

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 4.16 | Fallback triggered with `votes = 0` for a candidate | Bayesian formula's `v/(v+m)` term correctly goes to `0`, collapsing the score entirely to the dataset-mean prior `C` — must not divide-by-zero (`m` is always > 0 by config, so `v+m` is never zero even when `v=0`) | A restaurant with zero votes should be scored near the dataset average, not crash the formula or score as `0` outright |
| 4.17 | Fallback triggered with a candidate whose `rating` is `NaN` (unrated/new restaurant made it into the candidate set via a query with `min_rating=0`) | The Bayesian formula needs a defined behavior for `NaN` input — either exclude such candidates from fallback ranking entirely, or substitute the dataset mean `C` for `R` — this must be a deliberate choice, not whatever `NaN` arithmetic happens to produce | An unhandled `NaN` propagates through the score and silently corrupts the sort order for every candidate compared against it |
| 4.18 | Fallback templated explanation for a restaurant with `votes = 0` | Template must not read "rated X from 0 votes" in a way that sounds like a data error to the user — phrase defensively (e.g., "newly listed, rating not yet established") | A technically-accurate but confusing fallback message undermines trust in the degraded mode |
| 4.19 | Both the LLM path and fallback ranking are exercised in the same test run back-to-back (e.g., integration test toggling the API key) | Results are clearly and separately labelled per architecture §7.5 / Phase 5 Task "Fallback labelling" — a test asserting on the label itself, not just on result presence | Prevents a regression where fallback results silently stop being distinguishable from AI-generated ones |

---

## Phase 5 — Streamlit UI

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 5.1 | User submits the form with every field left at its default/empty state | Treated as "no preference" per Phase 2 (2.1) — runs successfully rather than being blocked by client-side required-field validation | The architecture's permissive `UserPreferences` design is pointless if the UI layer re-imposes a required-field rule on top of it |
| 5.2 | User selects a neighborhood from the dropdown, then the dataset is re-ingested and that neighborhood no longer exists in a later run | Dropdown is re-populated from the live DataFrame on each app load (via the cached loader), so a stale selection can't be submitted — Streamlit's rerun model naturally handles this as long as the dropdown isn't hardcoded | A hardcoded neighborhood list would drift out of sync with the data it's meant to represent |
| 5.3 | User types a location via free text (if free text is offered alongside/instead of a dropdown) that is a real neighborhood but in different casing or with extra whitespace | Normalized before being passed into `UserPreferences`/filtering, consistent with Phase 2's case-insensitive matching | The UI shouldn't need its own separate normalization logic duplicating Phase 2 — but the boundary between "UI trims whitespace" and "engine lowercases" should be explicit so it isn't done twice redundantly or not at all |
| 5.4 | User submits the form twice in rapid succession (double-click) before the first request completes | Second submission either is prevented (disabled button during spinner) or safely queues — must not fire two concurrent LLM calls that both render into the same results area causing a race | A naive Streamlit app without a submission guard can double-charge an API call for one user action |
| 5.5 | The pipeline call raises an unexpected, unhandled exception (something outside the documented failure modes — e.g., a bug) | UI catches it at the top level and shows a generic "something went wrong" message, never a raw traceback in the rendered page | Architecture §9's table is the *known* failure modes; the UI still needs a catch-all boundary for the unknown ones |
| 5.6 | Relaxation notice and fallback-mode badge both apply to the same response (ladder relaxed constraints **and** the LLM call failed) | Both notices render together without visually conflicting or one suppressing the other | These two conditions are independent (one is about data sparsity, the other about API availability) and can co-occur |
| 5.7 | Recommendation list contains fewer than 5 results because the candidate set itself was small (not a fallback or relaxation scenario — just genuinely few good matches) | Renders exactly as many cards as were returned; no placeholder "card" for missing slots, no implication that something failed | Fewer-than-5 is a valid, non-error outcome and must not look broken |
| 5.8 | `cost_for_two` for a displayed recommendation is `NaN` (candidate had unknown cost but matched on other criteria when no budget filter was active) | Card displays an explicit "cost not available" rather than rendering `"NaN"` or a blank/broken-looking field | A literal `NaN` leaking into rendered UI text is a common display bug when backend sentinel values aren't translated at the view layer |
| 5.9 | `rating` for a displayed recommendation is `NaN` (new/unrated restaurant surfaced under a `min_rating=0` query) | Card displays "Not yet rated" rather than `"NaN"` or `0.0` (which would misleadingly imply a poor rating) | Same class of bug as 5.8, specifically dangerous here because `0.0` reads as a real (bad) rating rather than "unknown" |
| 5.10 | Browser/session restarts mid-interaction (Streamlit reruns the whole script) | Cached dataset load (`st.cache_data`) is not re-fetched from Hugging Face; only the Parquet read re-executes if needed, and even that should be cache-hit on an unchanged file | A naive implementation without caching re-triggers a dataset reload on every single widget interaction, not just form submission — this is a correctness-adjacent performance edge case worth testing explicitly |

---

## Phase 6 — Polish and Hardening

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| 6.1 | Same `UserPreferences` submitted twice in one session | Second call is served from the in-memory cache keyed by the normalized preference hash — zero additional LLM calls | Architecture §10's stated cost lever; must actually be exercised, not just designed |
| 6.2 | Two *semantically* identical preference sets that differ in incidental representation (e.g., `extras=["family-friendly", "quick service"]` vs. `extras=["quick service", "family-friendly"]` — same set, different order) | Cache hashing normalizes order (e.g., sort the list before hashing) so these are treated as the same cache key | An order-sensitive hash would silently defeat the cache for the common case of a user re-submitting with lists built from different UI widget interaction orders |
| 6.3 | Cache grows unbounded across a very long session with many distinct queries | Explicit scope note: an in-memory, session-lifetime cache with no eviction is an accepted MVP tradeoff per architecture §14's "no persistence" stance — not a bug to fix now, but should be documented as a known limitation rather than silently ignored | Prevents this from being "discovered" later as if it were an oversight rather than a deliberate scope boundary |
| 6.4 | `README.md` setup steps followed exactly on a genuinely fresh machine (no prior `.env`, no prior Parquet file, no prior `pip install`) | Reaches a running app with zero undocumented manual steps | This is the actual exit criterion from Phase 6 — "sufficient for a fresh clone" must be verified literally, not assumed from familiarity with the existing dev environment |
| 6.5 | Every row of architecture §9's failure-mode table, triggered deliberately in sequence in one hardening pass | Each behaves exactly as that table documents — this edge-case catalog's Phase 1–5 entries are the mechanism for forcing each condition; Phase 6 is where they get run as a checklist rather than discovered ad hoc | Closes the loop between "designed for" (architecture) and "actually verified" (this catalog) |
| 6.6 | Logging captures a relaxation event, a grounding drop, and a fallback trigger all within one unusually difficult single request | All three log lines are distinguishable from each other in the log output (clear event names/levels), not merged into one ambiguous "something happened" entry | Multiple simultaneous degraded-mode conditions are exactly when good logging matters most, and exactly when a vague log format is least useful |

---

## Cross-Cutting Cases (span multiple phases)

| # | Scenario | Expected behavior | Why it matters |
|---|---|---|---|
| X.1 | A restaurant has `rating = NaN` **and** `cost_for_two = NaN` **and** empty `cuisines` (a maximally sparse row surviving ingestion) | Survives Phase 1 cleaning without being dropped (architecture never specifies dropping sparse-but-present rows); gets excluded from most filtered queries naturally by the `NaN`/empty-list semantics already specified per-field; if it ever reaches the LLM prompt or fallback ranking, both must handle it without crashing (ties back to 4.17 and 3.1) | The worst-case row is the union of every individual edge case above — worth one dedicated fixture row exercising all of them simultaneously, since bugs often hide in the interaction between fields rather than in any single field's handling |
| X.2 | The exact same query, run twice, once against a freshly-ingested Parquet file and once after a second ingestion run of the same raw dataset | Produces identical candidate sets and identical (temperature 0.3 allows minor wording drift, but not ranking drift) recommendation ordering | Validates end-to-end determinism of everything *except* the LLM's prose — the data pipeline and filtering/ranking logic should be fully reproducible |
| X.3 | A restaurant name collides with a JSON structural character sequence if string-concatenation were used anywhere instead of a JSON encoder (e.g., a name containing literal `": "` text) | No effect, because Phase 3 mandates a real JSON encoder throughout (3.2) — this case exists to confirm that *no* code path anywhere (prompt building, logging, caching keys) does manual string formatting of restaurant data into a structured format | A single ad hoc `f"{name}: {rating}"` sneaking into a log line or cache key is a plausible place for this class of bug to resurface outside the prompt builder itself |
