/* Frontend for the Vercel deployment (deployment plan Phase 3).
 *
 * Holds no business logic: it collects preferences, posts them to
 * /api/recommend, and renders whatever comes back. The shortlist, the
 * relaxation ladder, the grounding check and the fallback all stay server-side,
 * exactly as they do in the Streamlit build.
 *
 * Every string that came from the dataset or the model is written with
 * textContent, never innerHTML. Five restaurant names in this dataset begin
 * with "#" and one contains a backtick; names are data, not markup
 * (cross-cutting case X.3).
 */

const $ = (id) => document.getElementById(id);

const STATES = ["welcome", "loading", "results", "empty", "scope", "error"];
function show(state) {
  STATES.forEach((s) => { $(`state-${s}`).hidden = s !== state; });
  $("results").setAttribute("aria-busy", String(state === "loading"));
}

/* ---- display strings: mirrors src/ui/presentation.py --------------------
 * A null rating must read as "Not yet rated", never 0.0, which would look like
 * a real and terrible score; a null cost must not render as "null" or blank
 * (edge cases 5.8, 5.9). */

const n = (x) => x.toLocaleString("en-IN");

function ratingLabel(rating, votes) {
  if (rating === null || rating === undefined) return "Not yet rated";
  const r = rating.toFixed(1);
  if (!votes || votes <= 0) return `${r} \u2605 (no votes yet)`;
  if (votes === 1) return `${r} \u2605 (1 vote)`;
  return `${r} \u2605 (${n(votes)} votes)`;
}

function costLabel(cost) {
  if (cost === null || cost === undefined) return "Cost not available";
  return `\u20B9${n(Math.round(cost))} for two`;
}

const tierLabel = (tier) => (tier ? `${tier} budget` : "budget unknown");

/* ---- element helpers ---------------------------------------------------- */

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function tagPill(tag, className = "rec-tag") {
  const pill = el("span", className, tag);
  pill.dataset.tag = String(tag).trim().toLowerCase();
  return pill;
}

/* ---- theme -------------------------------------------------------------- *
 * The stylesheet holds both palettes. This only decides which one applies and
 * remembers the choice; the head of the page applies a saved one before the
 * first paint. With nothing saved there is no data-theme attribute at all, so
 * the page follows the operating system until the toggle is used. */

const darkQuery = window.matchMedia("(prefers-color-scheme: dark)");

function activeTheme() {
  return document.documentElement.getAttribute("data-theme")
    || (darkQuery.matches ? "dark" : "light");
}

/* The label names the mode you are in, and aria-pressed carries the state for
   a screen reader; the title says what pressing it does. */
function syncToggle() {
  const dark = activeTheme() === "dark";
  $("theme-toggle").setAttribute("aria-pressed", String(dark));
  $("theme-toggle-label").textContent = dark ? "Dark" : "Light";
  $("theme-toggle").title = dark
    ? "Switch to the light background"
    : "Switch to the black background";
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  syncToggle();
}

$("theme-toggle").addEventListener("click", () => {
  const next = activeTheme() === "dark" ? "light" : "dark";
  try { localStorage.setItem("theme", next); } catch (e) { /* storage blocked */ }
  applyTheme(next);
});

// Follow the system only while the reader has not chosen for themselves.
darkQuery.addEventListener("change", () => {
  let saved = null;
  try { saved = localStorage.getItem("theme"); } catch (err) { /* storage blocked */ }
  if (!saved) syncToggle();
});

syncToggle();

/* ---- form --------------------------------------------------------------- */

async function loadOptions() {
  const res = await fetch("/api/options");
  if (!res.ok) throw new Error(`options failed: ${res.status}`);
  const o = await res.json();

  $("stats").textContent =
    `${n(o.restaurant_count)} restaurants across ${o.neighbourhood_count} neighbourhoods`;

  // Vocabularies come from the data, never hardcoded here (edge case 5.2).
  for (const name of o.neighbourhoods) $("neighbourhood").append(new Option(name, name));
  for (const name of o.cuisines) $("cuisine").append(new Option(name, name));
  for (const b of o.budgets) $("budget").append(new Option(b.label, b.value ?? ""));

  for (const tag of o.tags) {
    const label = el("label", "chip");
    label.dataset.tag = tag;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.value = tag;
    label.append(box, el("span", null, tag));
    $("extras").append(label);
  }
}

function readPreferences() {
  const rating = parseFloat($("rating").value);
  return {
    location: $("neighbourhood").value || null,
    cuisine: $("cuisine").value || null,
    budget: $("budget").value || null,
    min_rating: rating,
    extras: [...$("extras").querySelectorAll("input:checked")].map((i) => i.value),
  };
}

/* ---- rendering ---------------------------------------------------------- */

function renderCard(position, rec) {
  const card = el("div", "rec-card");
  card.append(el("h3", null, `${position}. ${rec.name}`));
  card.append(el("p", "rec-where", `${rec.cuisine} \u00B7 ${rec.location}`));

  const facts = el("div", "rec-facts");
  const rating = ratingLabel(rec.rating, rec.votes);
  const [head, tail] = rating.split(" (");
  const ratingSpan = el("span", "rating", head);
  if (tail) ratingSpan.append(" ", el("span", "votes", `(${tail}`));
  facts.append(
    ratingSpan,
    el("span", "sep", "\u00B7"),
    el("span", null, costLabel(rec.cost_for_two)),
    el("span", "sep", "\u00B7"),
    el("span", "tier", tierLabel(rec.budget_tier)),
  );
  card.append(facts);

  card.append(el("p", "rec-why", rec.explanation));

  const tags = el("div", "rec-tags");
  for (const tag of rec.tags || []) tags.append(tagPill(tag));
  card.append(tags);

  const details = document.createElement("details");
  details.append(el("summary", null, "Address and service options"));
  details.append(el("p", null, rec.address));
  if (rec.service_types?.length) {
    const services = el("div", "rec-tags");
    for (const s of rec.service_types) services.append(tagPill(s));
    details.append(services);
  }
  card.append(details);
  return card;
}

function renderNotices(result) {
  const box = $("notices");
  box.replaceChildren();

  // Independent conditions: one is about data sparsity, the other about
  // provider availability, so both can show at once (edge case 5.6).
  if (result.source === "fallback" && result.recommendations.length) {
    const banner = el("div", "banner banner--butter");
    banner.append(el("strong", null, "Ranked from the dataset, not written by AI"));
    banner.append(el("span", null,
      "The language model was unavailable, so these are ordered by a rating and " +
      "review-volume score and the descriptions are generated from the data."));
    box.append(banner);
  }

  if (result.relaxations?.length) {
    const banner = el("div", "banner banner--sky");
    banner.append(el("strong", null, "We couldn't match everything you asked for, so we:"));
    const list = document.createElement("ul");
    for (const note of result.relaxations) list.append(el("li", null, note));
    banner.append(list);
    box.append(banner);
  }
}

function renderResult(result) {
  if (!result.recommendations.length) {
    $("empty-message").textContent = result.summary;
    show("empty");
    return;
  }
  renderNotices(result);
  const count = result.recommendations.length;
  $("results-count").textContent =
    `${count} recommendation${count === 1 ? "" : "s"}`;
  $("results-summary").textContent = result.summary;

  const cards = $("cards");
  cards.replaceChildren();
  // However many came back is however many render: fewer than five is a valid
  // outcome of a thin candidate set, not a failure to pad (edge case 5.7).
  result.recommendations.forEach((rec, i) => cards.append(renderCard(i + 1, rec)));
  show("results");
}

/* ---- submit ------------------------------------------------------------- */

async function onSubmit(event) {
  event.preventDefault();
  const button = $("submit");
  // A second click cannot spend a second request while one is in flight.
  if (button.disabled) return;
  button.disabled = true;
  show("loading");

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readPreferences()),
    });

    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.detail || `The server returned ${res.status}.`);
    }

    const data = await res.json();
    if (data.out_of_scope) {
      $("scope-message").textContent = data.out_of_scope.message;
      show("scope");
    } else {
      renderResult(data.result);
    }
  } catch (err) {
    $("error-message").textContent = String(err.message || err);
    show("error");
  } finally {
    button.disabled = false;
  }
}

/* ---- boot --------------------------------------------------------------- */

$("rating").addEventListener("input", (e) => {
  const v = parseFloat(e.target.value);
  $("rating-value").textContent = v === 0
    ? "Any rating \u2014 includes places too new to be rated"
    : `${v.toFixed(1)} and above`;
});

$("search").addEventListener("submit", onSubmit);

loadOptions().catch((err) => {
  $("error-message").textContent =
    `Could not load the restaurant list: ${err.message}`;
  show("error");
});
