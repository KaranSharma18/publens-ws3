/* PubLens front end. Plain JavaScript, no build step and no external libraries, so the demo
   works offline. Flow of one search:
     1. /api/search?mode=hybrid   fused BM25 + MedCPT results (fast)   -> shown immediately
     2. /api/search?mode=publens  + MedCPT cross-encoder re-ranking     -> list re-ordered
     3. /api/overview/stream      AI overview: draft, then every sentence verified (SSE)
     4. /api/pubmed               PubMed's own top 10 for the same text (side panel)        */
"use strict";

const $ = (sel, el = document) => el.querySelector(sel);
const $$ = (sel, el = document) => [...el.querySelectorAll(sel)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const fmtMs = (ms) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`);
const fmtNum = (n) => (n ?? 0).toLocaleString();
const pubmedUrl = (pmid) => `https://pubmed.ncbi.nlm.nih.gov/${pmid}/`;
const pubmedSearchUrl = (q) => `https://pubmed.ncbi.nlm.nih.gov/?term=${encodeURIComponent(q)}`;

const STAGE_NAMES = { bm25: "BM25", medcpt: "MedCPT", rrf: "RRF fusion", rerank: "Cross-encoder", final: "PubLens" };
const DEFAULT_PREFS = { mode: "publens", k: 20, rerankDepth: null, overview: true, profile: null,
  topK: 8, showGold: true, pubmed: true, yearMin: "", yearMax: "" };
// Only cosmetic choices survive a reload. The retrieval method, depth, filters and model profile
// always start from the server's defaults, so a rehearsal setting (say "BM25 only" or the offline
// profile) can never leak into the live demo.
const PERSISTED_PREFS = ["k", "showGold", "pubmed"];
const pick = (obj, keys) => Object.fromEntries(keys.filter((k) => obj && k in obj).map((k) => [k, obj[k]]));

const store = {
  get(key, fallback) {
    try { const v = localStorage.getItem(`publens.${key}`); return v === null ? fallback : JSON.parse(v); }
    catch { return fallback; }
  },
  set(key, value) { try { localStorage.setItem(`publens.${key}`, JSON.stringify(value)); } catch { /* private mode */ } },
};

const state = {
  status: null, examples: null, evalData: null,
  prefs: { ...DEFAULT_PREFS, ...pick(store.get("prefs", {}), PERSISTED_PREFS) },
  seq: 0, query: "", qid: null,
  prelim: null, result: null, rerankPending: false,
  ov: null, es: null, ovTimer: null,
  pubmed: null, tab: "results",
  expanded: new Set(), whyOpen: new Set(), showDetails: false,
};

// ------------------------------------------------------------------------------ helpers
async function api(path, params = {}) {
  const url = new URL(path, location.origin);
  for (const [k, v] of Object.entries(params)) {
    if (v !== null && v !== undefined && v !== "") url.searchParams.set(k, v);
  }
  const res = await fetch(url);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try { msg = (await res.json()).detail || msg; } catch { /* not JSON */ }
    throw new Error(msg);
  }
  return res.json();
}

function toast(text, ms = 2600) {
  const t = $("#toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, ms);
}

function prettyModel(id) {
  if (!id) return "";
  let s = String(id).replace(/^llm-judge:/, "").replace(/:j\d+$/, "").replace(/^protected\./, "");
  const known = { "gemini-3.5-flash": "Gemini 3.5 Flash", "gpt-5.5": "GPT-5.5", "mock-llm": "offline mock",
    "gemma-4-31b-it": "Gemma 4 31B", "gemini-flash-latest": "Gemini Flash", "Claude-Opus-5": "Claude Opus 5",
    "Claude-Sonnet-5": "Claude Sonnet 5" };
  return known[s] || s;
}

// Question words that bm25s's English stopword list keeps; not worth highlighting.
const NO_HIGHLIGHT = new Set(["which", "what", "when", "where", "whom", "whose", "why", "how", "does",
  "did", "can", "could", "should", "would", "might", "must", "shall", "also", "there", "these", "those"]);

function termRegex(terms) {
  const parts = (terms || []).filter((t) => t.length >= 3 && !NO_HIGHLIGHT.has(t))
    .map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"))
    .map((t) => (t.length >= 4 ? `${t}\\w*` : `${t}\\b`));
  return parts.length ? new RegExp(`\\b(?:${parts.join("|")})`, "gi") : null;
}

function highlight(text, re) {
  text = String(text ?? "");
  if (!re) return esc(text);
  let out = "";
  let last = 0;
  re.lastIndex = 0;
  for (const m of text.matchAll(re)) {
    out += esc(text.slice(last, m.index)) + `<mark>${esc(m[0])}</mark>`;
    last = m.index + m[0].length;
  }
  return out + esc(text.slice(last));
}

function snippet(text, re, max = 360) {
  const sents = String(text || "").match(/[^.!?]+(?:[.!?]+(?=\s|$)|$)/g) || [String(text || "")];
  const scored = sents.map((s, i) => ({ s: s.trim(), i, n: re ? (s.match(re) || []).length : 0 }));
  const best = [...scored].sort((a, b) => b.n - a.n || a.i - b.i).slice(0, 2).sort((a, b) => a.i - b.i);
  let out = best.map((b) => b.s).join(" … ");
  if (best[0] && best[0].i > 0) out = "… " + out;
  return out.length > max ? out.slice(0, max).replace(/\s+\S*$/, "") + " …" : out;
}

function formatAuthors(a) {
  if (!a || !a.length) return "";
  return a.slice(0, 3).join(", ") + (a.length > 3 ? ", et al." : "");
}

const INTERESTING_TYPES = ["Meta-Analysis", "Systematic Review", "Randomized Controlled Trial", "Review",
  "Clinical Trial", "Practice Guideline", "Guideline", "Observational Study", "Case Reports"];

// ------------------------------------------------------------------------------ boot
async function boot() {
  applyTheme(store.get("theme", null));
  bindUI();
  await waitReady();
  try { state.examples = await api("/api/examples", { n: 8 }); } catch { state.examples = null; }
  renderHome();
  const params = new URLSearchParams(location.search);
  if (params.get("q")) search(params.get("q"), { qid: params.get("qid"), push: false });
  else showHome();
}

async function waitReady() {
  for (;;) {
    try {
      const s = await api("/api/status");
      state.status = s;
      if (state.prefs.profile && !s.profiles.some((p) => p.name === state.prefs.profile && p.available)) state.prefs.profile = null;
      if (s.state === "ready") { $("#boot").hidden = true; renderCorpusLine(); return; }
      $("#boot").hidden = false;
      $("#boot-msg").textContent = s.state === "error" ? `Startup failed: ${s.error}` : s.message;
      $("#boot-log").textContent = (s.log || []).join("\n");
    } catch {
      $("#boot").hidden = false;
      $("#boot-msg").textContent = "Waiting for the PubLens server…";
    }
    await sleep(1500);
  }
}

function applyTheme(theme) {
  const t = theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  document.documentElement.dataset.theme = t;
}

function bindUI() {
  $("#search-form").addEventListener("submit", (e) => { e.preventDefault(); search($("#q").value); });
  $("#hero-form").addEventListener("submit", (e) => { e.preventDefault(); search($("#hero-q").value); });
  $("#brand").addEventListener("click", (e) => { e.preventDefault(); history.pushState({}, "", "/"); showHome(); });
  $("#btn-theme").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    store.set("theme", next);
    applyTheme(next);
  });
  $("#btn-settings").addEventListener("click", openSettings);
  $("#btn-how").addEventListener("click", openHow);
  $("#btn-random").addEventListener("click", () => {
    const all = state.examples?.benchmark_all || [];
    if (!all.length) return toast("This corpus has no benchmark questions.");
    const pick = all[Math.floor(Math.random() * all.length)];
    search(pick.question, { qid: pick.qid });
  });
  $$("[data-close]").forEach((b) => b.addEventListener("click", closePanels));
  $("#drawer").addEventListener("click", (e) => { if (e.target.id === "drawer") closePanels(); });
  $("#modal").addEventListener("click", (e) => { if (e.target.id === "modal") closePanels(); });
  $$(".tab").forEach((t) => t.addEventListener("click", () => setTab(t.dataset.tab)));
  window.addEventListener("popstate", () => {
    const p = new URLSearchParams(location.search);
    if (p.get("q")) search(p.get("q"), { qid: p.get("qid"), push: false }); else showHome();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closePanels();
    if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName)) {
      e.preventDefault();
      const input = $("#home").hidden ? $("#q") : $("#hero-q");
      input.focus();
      input.select();
    }
  });
  // one tooltip for everything with data-tip
  document.addEventListener("mouseover", (e) => {
    const el = e.target.closest("[data-tip]");
    if (!el) return;
    showTip(el);
    const doc = el.dataset.doc;
    if (doc) $$(`.result[data-doc="${CSS.escape(doc)}"]`).forEach((r) => r.classList.add("flash"));
  });
  document.addEventListener("mouseout", (e) => {
    const el = e.target.closest("[data-tip]");
    if (!el) return;
    $("#tooltip").hidden = true;
    $$(".result.flash").forEach((r) => r.classList.remove("flash"));
  });
  document.addEventListener("click", onClick);
}

function showTip(el) {
  const tip = $("#tooltip");
  tip.innerHTML = el.dataset.tip;
  tip.hidden = false;
  const r = el.getBoundingClientRect();
  const w = tip.offsetWidth;
  const h = tip.offsetHeight;
  let left = Math.min(Math.max(8, r.left + r.width / 2 - w / 2), innerWidth - w - 8);
  let top = r.bottom + 8;
  if (top + h > innerHeight - 8) top = r.top - h - 8;
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function onClick(e) {
  const t = e.target.closest("[data-action]");
  if (!t) return;
  const a = t.dataset.action;
  const doc = t.dataset.doc;
  if (a === "ask") { e.preventDefault(); search(t.dataset.q, { qid: t.dataset.qid || null }); }
  else if (a === "toggle-abs") { state.expanded.has(doc) ? state.expanded.delete(doc) : state.expanded.add(doc); rerenderResults(); }
  else if (a === "toggle-why") { state.whyOpen.has(doc) ? state.whyOpen.delete(doc) : state.whyOpen.add(doc); rerenderResults(); }
  else if (a === "goto") {
    e.preventDefault();
    setTab("results");
    const card = $(`.result[data-doc="${CSS.escape(doc)}"]`);
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      card.classList.add("flash");
      setTimeout(() => card.classList.remove("flash"), 1600);
    }
  } else if (a === "details") { state.showDetails = !state.showDetails; renderOverview(); }
  else if (a === "retry-ov") { if (state.result) startOverview(state.result); }
  else if (a === "use-offline") { state.prefs.profile = "offline"; savePrefs(); if (state.result) startOverview(state.result); }
  else if (a === "toggle-gold") { state.prefs.showGold = !state.prefs.showGold; savePrefs(); rerenderResults(); renderCompare(state.result); renderBenchmark(state.result); }
}

function closePanels() {
  const wasSettings = !$("#drawer").hidden;
  $("#drawer").hidden = true;
  $("#modal").hidden = true;
  if (wasSettings && state.settingsDirty && state.query) { state.settingsDirty = false; search(state.query, { qid: state.qid, push: false }); }
}

function savePrefs() { store.set("prefs", pick(state.prefs, PERSISTED_PREFS)); }

// ------------------------------------------------------------------------------ home
function showHome() {
  state.seq++;
  closeOverviewStream();
  document.body.classList.add("is-home");
  $("#home").hidden = false;
  $("#results-view").hidden = true;
  $("#q").value = "";
  document.title = "PubLens · verified biomedical search";
  updatePubmedLink("");
  setTimeout(() => $("#hero-q").focus(), 30);
}

function showResults() {
  document.body.classList.remove("is-home");
  $("#home").hidden = true;
  $("#results-view").hidden = false;
}

function renderCorpusLine() {
  const c = state.status.corpus;
  const years = c.year_range ? ` · ${c.year_range[0]}–${c.year_range[1]}` : "";
  $("#corpus-line").innerHTML = `Searching <b>${fmtNum(c.documents)}</b> abstracts in <b>${esc(c.name)}</b>${years}` +
    (c.benchmark_queries ? ` · ${c.benchmark_queries} benchmark questions with gold labels` : "") +
    ` · models on ${esc(state.status.device.toUpperCase())}`;
}

function renderHome() {
  const ex = state.examples;
  const featured = ex?.featured || [];
  $("#featured-wrap").hidden = !featured.length;
  $("#featured-examples").innerHTML = featured.map((f) =>
    `<button class="chip featured" data-action="ask" data-q="${esc(f.question)}" data-qid="${esc(f.qid || "")}"` +
    `${f.note ? ` title="${esc(f.note)}"` : ""}>${f.type ? `<span class="type">${esc(f.type)}</span>` : ""}${esc(f.question)}</button>`).join("");
  const bench = ex?.benchmark || [];
  $("#bench-examples").innerHTML = bench.length
    ? bench.map((b) => `<button class="chip" data-action="ask" data-q="${esc(b.question)}" data-qid="${esc(b.qid)}">` +
      `${b.type ? `<span class="type">${esc(b.type)}</span>` : ""}${esc(b.question)}</button>`).join("")
    : `<span class="muted small">This corpus has no benchmark questions (queries.json + qrels.json).</span>`;
  $("#btn-random").hidden = !bench.length || !!ex?.benchmark_fixed;
  const plain = ex?.plain || [];
  $("#plain-examples").innerHTML = plain.map((p) =>
    `<button class="chip" data-action="ask" data-q="${esc(p.question)}">${esc(p.question)}</button>`).join("");
  $("#plain-examples").previousElementSibling.hidden = !plain.length;
}

function updatePubmedLink(q) {
  const a = $("#btn-pubmed");
  a.href = q ? pubmedSearchUrl(q) : "https://pubmed.ncbi.nlm.nih.gov/";
}

function setTab(tab) {
  state.tab = tab;
  $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === tab));
  $("#results").hidden = tab !== "results";
  $("#compare").hidden = tab !== "compare";
}

// ------------------------------------------------------------------------------ search
async function search(q, opts = {}) {
  q = (q || "").trim().replace(/\s+/g, " ");
  if (!q) return;
  if (state.status?.state !== "ready") { toast("PubLens is still starting…"); return; }
  const seq = ++state.seq;
  closeOverviewStream();
  Object.assign(state, { query: q, qid: opts.qid || null, prelim: null, result: null, pubmed: null, ov: null,
    rerankPending: false, showDetails: false });
  state.expanded.clear();
  state.whyOpen.clear();
  $("#q").value = q;
  $("#hero-q").value = q;
  if (opts.push !== false) {
    const qs = new URLSearchParams({ q });
    if (state.qid) qs.set("qid", state.qid);
    history.pushState({}, "", `?${qs}`);
  }
  document.title = `${q} · PubLens`;
  showResults();
  setTab(state.tab);
  updatePubmedLink(q);
  renderSkeleton();
  ["#benchmark-card", "#expert-card", "#pubmed-card"].forEach((s) => { $(s).hidden = true; });
  const p = state.prefs;
  const base = { q, k: p.k, qid: state.qid, year_min: p.yearMin, year_max: p.yearMax };
  state.ov = p.overview ? { phase: "retrieving" } : null;
  renderOverview();
  renderPipeline(null);
  try {
    if (p.mode === "publens") {
      const prelim = await api("/api/search", { ...base, mode: "hybrid" });
      if (seq !== state.seq) return;
      state.prelim = prelim;
      state.rerankPending = true;
      renderResults(prelim);
      renderPipeline(prelim);
      renderCompare(prelim);
    }
    const res = await api("/api/search", { ...base, mode: p.mode, rerank_depth: p.rerankDepth });
    if (seq !== state.seq) return;
    state.result = res;
    state.rerankPending = false;
    renderResults(res);
    renderPipeline(res);
    renderBenchmark(res);
    renderExpert(res);
    renderCompare(res);
    if (p.overview) startOverview(res); else renderOverview();
    if (p.pubmed && state.status.pubmed_compare) loadPubmed(q, seq);
  } catch (err) {
    if (seq !== state.seq) return;
    state.rerankPending = false;
    state.ov = null;
    renderOverview();
    $("#results").innerHTML = `<div class="ov-error">Search failed: ${esc(err.message)}</div>`;
  }
}

function renderSkeleton() {
  $("#list-meta").textContent = "Searching…";
  $("#results").innerHTML = Array.from({ length: 4 }, () =>
    `<div class="result skeleton"><div></div><div><div class="sk" style="width:72%"></div>` +
    `<div class="sk" style="width:40%"></div><div class="sk"></div><div class="sk" style="width:88%"></div></div></div>`).join("");
  $("#compare").innerHTML = "";
}

function rerenderResults() {
  const res = state.result || state.prelim;
  if (res) renderResults(res);
}

function citedMap() {
  const map = new Map();
  const r = state.ov?.result;
  if (!r) return map;
  const nums = rankMap();
  r.sentences.forEach((s, si) => (s.pmids || []).forEach((p) => {
    if (!map.has(p)) map.set(p, []);
    if (nums.has(p) && !map.get(p).includes(nums.get(p))) map.get(p).push(nums.get(p));
  }));
  return map;
}

function rankMap() {
  const res = state.result || state.prelim;
  return new Map((res?.hits || []).map((h) => [h.doc_id, h.rank]));
}

function renderResults(res) {
  const re = termRegex(res.query_terms);
  const cited = citedMap();
  const pending = state.rerankPending && res === state.prelim;
  const depth = state.prefs.rerankDepth ?? state.status.retrieval.rerank_depth;
  let html = "";
  if (pending) {
    html += `<div class="prelim-banner"><span class="spinner"></span><span>Showing fused BM25 + MedCPT results. ` +
      `The MedCPT cross-encoder is re-reading the top ${depth} with your question…</span></div>`;
  }
  if (!res.hits.length) html += `<div class="card side">No results. Try different words.</div>`;
  const nReranked = res.hits.filter((h) => h.reranked).length;
  res.hits.forEach((h, i) => {
    if (res.mode === "publens" && nReranked && i === nReranked) {
      html += `<div class="divider">below: fused order (not re-scored by the cross-encoder)</div>`;
    }
    html += resultCard(h, res, re, cited.get(h.doc_id) || [], pending);
  });
  $("#results").innerHTML = html;
  const filt = res.params.filtered_documents != null ? ` (year filter: ${fmtNum(res.params.filtered_documents)} eligible)` : "";
  $("#list-meta").innerHTML = `Top ${res.hits.length} of ${fmtNum(res.documents)} abstracts${esc(filt)} · ${esc(res.mode_label)}`;
}

function resultCard(h, res, re, citedNums, pending) {
  const link = h.pmid ? pubmedUrl(h.pmid) : (h.url || null);
  const title = highlight(h.title || "(no title)", re);
  const meta = [];
  if (h.authors?.length) meta.push(`<span>${esc(formatAuthors(h.authors))}</span>`);
  if (h.journal) meta.push(`<span class="journal">${esc(h.journal_abbrev || h.journal)}</span>`);
  if (h.year) meta.push(`<span>${esc(h.year)}</span>`);
  meta.push(h.pmid ? `<span>PMID <a href="${pubmedUrl(h.pmid)}" target="_blank" rel="noopener">${esc(h.pmid)}</a></span>`
    : `<span class="mono">${esc(h.doc_id)}</span>`);
  const types = (h.publication_types || []).filter((t) => INTERESTING_TYPES.includes(t)).slice(0, 2);
  const expanded = state.expanded.has(h.doc_id);
  let abs;
  if (!h.abstract) abs = `<span class="faint">No abstract available.</span>`;
  else if (expanded && h.sections?.length) {
    abs = h.sections.map((s) => `<p>${s.label ? `<span class="label">${esc(s.label)}</span> ` : ""}${highlight(s.text, re)}</p>`).join("");
  } else if (expanded) abs = `<p>${highlight(h.abstract, re)}</p>`;
  else abs = highlight(snippet(h.abstract, re), re);
  const badges = [];
  if (citedNums.length) {
    badges.push(`<span class="pill brand" title="This abstract is cited in the AI overview">✦ Cited in overview</span>`);
  }
  const showGold = state.prefs.showGold && h.gold !== undefined;
  if (showGold && h.gold > 0) badges.push(`<span class="pill gold" title="BioASQ experts marked this article relevant">★ Gold article</span>`);
  if (h.reranked && !pending) {
    badges.push(`<span class="pill teal" title="MedCPT cross-encoder relevance logit">cross-encoder ${h.score.toFixed(2)}</span>`);
    const from = h.ranks.rrf;
    if (from && from !== h.rank) {
      const d = from - h.rank;
      badges.push(`<span class="move ${d > 0 ? "up" : "down"}" title="Fused (RRF) rank ${from} → final rank ${h.rank}">` +
        `${d > 0 ? "↑" : "↓"} ${Math.abs(d)}</span>`);
    }
  } else if (!h.reranked) {
    badges.push(`<span class="pill" title="${esc(h.score_kind)}">${esc(h.score_kind)} ${Number(h.score).toFixed(h.score_kind === "RRF score" ? 4 : 3)}</span>`);
  }
  for (const t of types) badges.push(`<span class="pill">${esc(t)}</span>`);
  badges.push(`<button class="btn link small" data-action="toggle-abs" data-doc="${esc(h.doc_id)}">${expanded ? "Show less" : "Full abstract"}</button>`);
  badges.push(`<button class="btn link small" data-action="toggle-why" data-doc="${esc(h.doc_id)}">Why rank ${h.rank}?</button>`);
  return `<article class="result${citedNums.length ? " cited" : ""}" data-doc="${esc(h.doc_id)}">
    <div class="rank">${h.rank}</div>
    <div>
      <div class="r-title">${link ? `<a href="${esc(link)}" target="_blank" rel="noopener">${title}</a>` : title}</div>
      <div class="r-meta">${meta.join('<span class="dot">·</span>')}</div>
      <div class="r-abs">${abs}</div>
      <div class="r-badges">${badges.join("")}</div>
      ${state.whyOpen.has(h.doc_id) ? whyPanel(h, res) : ""}
    </div>
  </article>`;
}

function whyPanel(h, res) {
  const rows = [];
  const depth = res.params.first_stage_depth;
  const fmt = (stage, v) => (v === null || v === undefined ? "–"
    : stage === "rrf" ? v.toFixed(4) : stage === "bm25" ? v.toFixed(2) : v.toFixed(3));
  for (const st of ["bm25", "medcpt", "rrf", "rerank"]) {
    if (!(st in h.ranks)) continue;
    const r = h.ranks[st];
    rows.push(`<tr><td>${STAGE_NAMES[st]}</td><td>${r ? `#${r}` : `<span class="faint">not in top ${fmtNum(depth)}</span>`}</td>` +
      `<td>${fmt(st, h.scores[st])}</td></tr>`);
  }
  const r = h.ranks;
  const parts = [];
  if (r.bm25 && r.medcpt) parts.push(`Both retrievers found it: keyword match ranked it #${r.bm25} and semantic match #${r.medcpt}.`);
  else if (r.medcpt && "bm25" in r) parts.push(`Only the semantic retriever (MedCPT) found it (#${r.medcpt}): it matches the meaning of the question even where the words differ.`);
  else if (r.bm25 && "medcpt" in r) parts.push(`Only the keyword retriever (BM25) found it (#${r.bm25}).`);
  if (r.rrf) parts.push(`Fusion put it at #${r.rrf}.`);
  if (r.rerank && r.rrf) {
    const d = r.rrf - r.rerank;
    parts.push(d > 0 ? `The cross-encoder read the abstract with the question and moved it up ${d} place${d > 1 ? "s" : ""}.`
      : d < 0 ? `The cross-encoder moved it down ${-d} place${d < -1 ? "s" : ""}.` : "The cross-encoder kept its place.");
  }
  return `<div class="why"><b>How this result was ranked</b>
    <table><thead><tr><th>Stage</th><th>Rank</th><th>Score</th></tr></thead><tbody>${rows.join("")}</tbody></table>
    <div class="muted" style="margin-top:6px">${esc(parts.join(" "))}</div></div>`;
}

// ------------------------------------------------------------------------------ pipeline card
function renderPipeline(res) {
  const pending = !res || (state.rerankPending && res === state.prelim);
  const mode = state.prefs.mode;
  const want = { publens: ["bm25", "medcpt", "rrf", "rerank"], hybrid: ["bm25", "medcpt", "rrf"], medcpt: ["medcpt"], bm25: ["bm25"] }[mode];
  const timings = Object.fromEntries((res?.stages || []).map((s) => [s.stage, s]));
  const desc = { bm25: "keyword match, title + abstract", medcpt: "semantic match, MedCPT encoders",
    rrf: "reciprocal rank fusion, k = 60", rerank: "reads question + abstract together" };
  let n = 0;
  let html = `<div class="card-title"><h2>Search pipeline</h2><span class="pill brand">${esc(mode === "publens" ? "PubLens" : mode.toUpperCase())}</span></div>`;
  for (const st of ["bm25", "medcpt", "rrf", "rerank"]) {
    const t = timings[st];
    const on = want.includes(st);
    n += on ? 1 : 0;
    let right = "";
    if (!on) right = "skipped";
    else if (t) {
      const extra = st === "rerank" ? ` · ${t.candidates} re-scored${t.cached ? `, ${t.cached} cached` : ""}`
        : ` · ${fmtNum(t.candidates)}`;
      right = `${fmtMs(t.ms)}<div class="faint">${extra.replace(/^ · /, "")}</div>`;
    } else right = `<span class="spinner"></span>`;
    html += `<div class="stage-row${on ? "" : " skip"}${on && !t ? " pending" : ""}">
      <span class="num">${on ? n : "–"}</span>
      <div><div class="name">${STAGE_NAMES[st]}</div><div class="desc">${desc[st]}</div></div>
      <div class="ms">${right}</div></div>`;
  }
  if (state.prefs.overview) {
    const ov = state.ov || {};
    const label = { retrieving: "waiting for results", start: "starting", generating: "writing…", draft: "checking…",
      verifying: `verifying ${ov.checks || ""} citations…`, repairing: "repairing…", done: "", error: "failed" }[ov.phase] ?? "";
    const right = ov.phase === "done" ? `${ov.result.elapsed_s} s<div class="faint">${ov.result.meta?.llm_cached ? "from cache" : "live"}</div>`
      : ov.phase === "error" ? `<span style="color:var(--bad)">failed</span>` : `<span class="faint">${esc(label)}</span>`;
    html += `<div class="stage-row${ov.phase && !["done", "error"].includes(ov.phase) ? " pending" : ""}">
      <span class="num">✦</span>
      <div><div class="name">AI overview + verification</div><div class="desc">top ${state.prefs.topK} abstracts → LLM → judge</div></div>
      <div class="ms">${right}</div></div>`;
  }
  if (res && !pending) html += `<div class="total-row"><span>Retrieval total</span><span>${fmtMs(res.total_ms)}</span></div>`;
  $("#pipeline-card").innerHTML = html;
}

// ------------------------------------------------------------------------------ benchmark
function renderBenchmark(res) {
  const card = $("#benchmark-card");
  const b = res?.benchmark;
  if (!b) { card.hidden = true; return; }
  card.hidden = false;
  const order = ["bm25", "medcpt", "rrf", "final"].filter((k) => b.scorecards[k]);
  const label = (k) => (k === "final" ? (res.mode === "publens" ? "PubLens" : "Shown list") : STAGE_NAMES[k]);
  const rows = order.map((k) => {
    const s = b.scorecards[k];
    const pct = b.relevant ? Math.round((100 * s["found@10"]) / Math.min(10, b.relevant)) : 0;
    return `<span class="lbl">${label(k)}</span><div class="bar${k === "final" ? " final" : ""}"><span style="width:${Math.min(100, pct)}%"></span></div>` +
      `<span class="val">${s["found@10"]}/${Math.min(10, b.relevant)} · ${s["ndcg@10"].toFixed(2)}</span>`;
  }).join("");
  card.innerHTML = `<div class="card-title"><h2>★ Benchmark question</h2>${b.type ? `<span class="pill teal">${esc(b.type)}</span>` : ""}</div>
    <div class="small muted" style="margin-bottom:10px">BioASQ experts marked <b>${b.relevant}</b> article${b.relevant === 1 ? "" : "s"} in this corpus as relevant.
    Gold articles in the top 10 · nDCG@10, per retriever:</div>
    <div class="score-grid">${rows}</div>
    <label class="switch small" style="margin-top:12px"><input type="checkbox" data-action="toggle-gold" ${state.prefs.showGold ? "checked" : ""}> Mark gold articles in the results</label>`;
}

function renderExpert(res) {
  const card = $("#expert-card");
  const e = res?.expert;
  if (!e || !e.ideal_answer) { card.hidden = true; return; }
  card.hidden = false;
  let exact = "";
  const ea = e.exact_answer;
  if (ea !== undefined && ea !== null && ea !== "") {
    let txt;
    if (typeof ea === "string") txt = ea;
    else if (Array.isArray(ea)) txt = ea.map((x) => (Array.isArray(x) ? x[0] : x)).filter(Boolean).slice(0, 12).join("; ");
    if (txt) exact = `<div class="exact"><b>Exact answer:</b> ${esc(txt)}</div>`;
  }
  card.innerHTML = `<div class="card-title"><h2>BioASQ expert answer</h2>${e.type ? `<span class="pill">${esc(e.type)}</span>` : ""}</div>
    <details><summary>Show the reference answer (to compare with the AI overview)</summary>
    <div class="expert-text" style="margin-top:8px">${esc(e.ideal_answer)}</div>${exact}</details>`;
}

// ------------------------------------------------------------------------------ compare retrievers
function renderCompare(res) {
  const box = $("#compare");
  if (!res) { box.innerHTML = ""; return; }
  const cols = ["bm25", "medcpt", "rrf", "rerank"].filter((k) => res.stage_top?.[k]);
  const subs = { bm25: "Keyword match (lexical)", medcpt: "Semantic match (dense)", rrf: "BM25 + MedCPT fused",
    rerank: "Fused, then re-read by the cross-encoder (final)" };
  const goldOn = state.prefs.showGold && res.benchmark;
  box.innerHTML = cols.map((k) => {
    const items = res.stage_top[k];
    const found = items.filter((i) => i.gold > 0).length;
    return `<div class="cmp-col${k === cols[cols.length - 1] ? " final" : ""}">
      <h3>${k === "rerank" ? "PubLens" : STAGE_NAMES[k]}</h3>
      <div class="sub">${subs[k]}${goldOn ? `<div class="cmp-score">★ ${found} gold in top 10</div>` : ""}</div>
      ${items.map((it, i) => `<div class="cmp-item${goldOn && it.gold > 0 ? " gold" : ""}"><span class="n">${i + 1}</span>
        <span class="t" title="${esc(it.title)}">${esc(it.title.length > 110 ? it.title.slice(0, 108) + "…" : it.title)}</span></div>`).join("")}
    </div>`;
  }).join("") + (cols.length < 2 ? `<div class="muted small">Switch the retrieval method to PubLens in Settings to compare all four stages.</div>` : "");
}

// ------------------------------------------------------------------------------ overview
function closeOverviewStream() {
  if (state.es) { state.es.close(); state.es = null; }
  clearInterval(state.ovTimer);
}

function startOverview(res) {
  closeOverviewStream();
  const topK = state.prefs.topK;
  const ids = res.hits.slice(0, topK).map((h) => h.doc_id);
  const profile = state.prefs.profile || state.status.overview.profile;
  if (!ids.length) { state.ov = { phase: "error", error: "No abstracts were retrieved, so there is nothing to summarize." }; renderOverview(); return; }
  state.ov = { phase: "start", profile, t0: performance.now(), checks: 0 };
  renderOverview();
  renderPipeline(res);
  const qs = new URLSearchParams({ q: res.query, ids: ids.join(","), profile, top_k: topK });
  const es = new EventSource(`/api/overview/stream?${qs}`);
  const seq = state.seq;
  state.es = es;
  state.ovTimer = setInterval(() => {
    const el = $("#ov-elapsed");
    if (el && state.ov?.t0) el.textContent = `${((performance.now() - state.ov.t0) / 1000).toFixed(0)} s`;
  }, 500);
  es.onmessage = (ev) => {
    if (seq !== state.seq) { es.close(); return; }
    const msg = JSON.parse(ev.data);
    const ov = state.ov;
    if (msg.type === "generating") { ov.phase = "generating"; ov.model = msg.model; }
    else if (msg.type === "draft") { ov.phase = "draft"; ov.draft = msg; }
    else if (msg.type === "verifying") { ov.phase = "verifying"; ov.checks = msg.checks; ov.judge = msg.judge; }
    else if (msg.type === "repairing") { ov.phase = "repairing"; }
    else if (msg.type === "done") { ov.phase = "done"; ov.result = msg.result; closeOverviewStream(); rerenderResults(); }
    else if (msg.type === "error") { ov.phase = "error"; ov.error = msg.message; closeOverviewStream(); }
    renderOverview();
    renderPipeline(state.result);
  };
  es.onerror = () => {
    if (seq === state.seq && state.ov && !["done", "error"].includes(state.ov.phase)) {
      state.ov.phase = "error";
      state.ov.error = "Lost the connection to the PubLens server.";
      renderOverview();
      renderPipeline(state.result);
    }
    closeOverviewStream();
  };
}

function citeChip(pmid, nums, label, detail, extra = "") {
  const n = nums.get(pmid);
  const hit = (state.result?.hits || []).find((h) => h.doc_id === pmid);
  const cls = label === "entailed" ? "ok" : label === "contradicted" ? "bad" : label ? "warn" : "";
  const verdict = label === "entailed" ? "supports this sentence" : label === "contradicted" ? "contradicts this sentence"
    : label ? "does not support this sentence on its own" : "verification pending";
  const tip = `<b>[${n ?? "?"}] ${esc(hit?.title || pmid)}</b>${hit?.year ? ` (${esc(hit.year)})` : ""}` +
    `<div class="tt-row">Judge: this abstract ${verdict}.</div>` +
    (detail?.reason ? `<div class="tt-row"><i>“${esc(detail.reason)}”</i></div>` : "") + extra;
  return `<span class="cite ${cls}" data-action="goto" data-doc="${esc(pmid)}" data-tip="${esc(tip)}">${n ?? esc(pmid)}</span>`;
}

function verdictMark(s, nums) {
  if (s.support_mode === "abstention") return "";
  let cls, sym, head;
  if (s.supported) {
    cls = "ok"; sym = "✓";
    head = s.support_mode === "combined"
      ? "Supported when its cited abstracts are read together (no single one states all of it)."
      : "Supported: a cited abstract states this.";
  } else if (s.contradicted) { cls = "bad"; sym = "✗"; head = "Contradicted by a cited abstract."; }
  else if (s.support_mode === "uncited") { cls = "warn"; sym = "!"; head = "No valid citation."; }
  else { cls = "warn"; sym = "!"; head = "Not supported by the abstracts it cites."; }
  let tip = `<b>${head}</b>`;
  for (const [p, d] of Object.entries(s.details || {})) {
    if (d.reason) tip += `<div class="tt-row">[${nums.get(p) ?? p}] ${esc(d.reason)}</div>`;
  }
  if (s.combined_reason) tip += `<div class="tt-row">Together: ${esc(s.combined_reason)}</div>`;
  if (s.dropped_pmids?.length) tip += `<div class="tt-row">Dropped (not among the given abstracts): ${esc(s.dropped_pmids.join(", "))}</div>`;
  return `<span class="vmark ${cls}" data-tip="${esc(tip)}">${sym}</span>`;
}

function renderOverview() {
  const box = $("#overview");
  const ov = state.ov;
  if (!state.prefs.overview || !ov) { box.hidden = true; return; }
  box.hidden = false;
  const nums = rankMap();
  const profile = state.status.profiles.find((p) => p.name === (ov.profile || state.prefs.profile || state.status.overview.profile));
  let head = `<div class="ov-head"><h2><span class="spark">✦</span> AI overview</h2><div class="ov-summary">`;
  let body = "";
  let foot = "";
  if (ov.phase === "done") {
    const r = ov.result;
    const scored = r.sentences.filter((s) => s.support_mode !== "abstention");
    const sup = scored.filter((s) => s.supported).length;
    if (!r.answerable) head += `<span class="pill">Abstracts do not answer this</span>`;
    else if (scored.length) {
      head += `<span class="pill ${sup === scored.length ? "ok" : "warn"}" title="Sentences the judge found supported by their citations">` +
        `${sup === scored.length ? "✓" : "!"} ${sup}/${scored.length} sentences verified</span>`;
    }
    if (r.sentences.some((s) => s.contradicted)) head += `<span class="pill bad">✗ contradiction flagged</span>`;
    if (r.notes_disagreement) head += `<span class="pill gold" title="The answer says the studies disagree">Studies disagree</span>`;
    body = r.sentences.map((s) => {
      const cls = s.support_mode === "abstention" ? "abstain" : s.supported ? "" : s.contradicted ? "contradicted" : "unsupported";
      const chips = (s.pmids || []).map((p) => citeChip(p, nums, s.details?.[p]?.label, s.details?.[p])).join("");
      return `<span class="sent ${cls}">${esc(s.text)}</span>${chips}${verdictMark(s, nums)} `;
    }).join("");
    const cached = r.meta?.llm_cached;
    foot = `<span>Written by <b>${esc(prettyModel(r.meta?.llm))}</b></span><span class="sep">·</span>` +
      `<span>checked by <b>${esc(prettyModel(r.judge))}</b></span><span class="sep">·</span>` +
      `<span>${r.elapsed_s} s${cached ? " (from cache)" : ""}</span><span class="sep">·</span>` +
      `<span>from the top ${r.given_pmids.length} abstracts</span>` +
      `<button class="btn link small" data-action="details" style="margin-left:auto">${state.showDetails ? "Hide" : "Show"} verification details</button>`;
    if (state.showDetails) foot += detailsTable(r, nums);
  } else if (ov.phase === "error") {
    const offline = state.status.profiles.find((p) => p.name === "offline");
    body = `<div class="ov-error"><b>The AI overview could not be produced.</b><div>${esc(ov.error)}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap"><button class="btn small" data-action="retry-ov">Try again</button>
      ${offline && profile?.name !== "offline" ? `<button class="btn small" data-action="use-offline">Use the offline profile</button>` : ""}</div></div>`;
  } else {
    head += `<span class="pill brand"><span class="spinner"></span>&nbsp;<span id="ov-elapsed">0 s</span></span>`;
    const phases = ["retrieving", "start", "generating", "draft", "verifying", "repairing"];
    const at = phases.indexOf(ov.phase);
    const step = (i, text) => {
      const cls = at > i ? "done" : at === i || (i === 1 && at === 2) ? "active" : "";
      return `<div class="step ${cls}"><span class="dot">${at > i ? "✓" : i + 1}</span>${text}</div>`;
    };
    const model = prettyModel(ov.model) || (profile ? profile.label.split("·").pop().trim() : "the LLM");
    const reranking = state.prefs.mode === "publens" ? "Retrieving and re-ranking the evidence" : "Retrieving the evidence";
    body = `<div class="steps">
      ${step(0, reranking)}
      ${`<div class="step ${at >= 3 ? "done" : at >= 1 ? "active" : ""}"><span class="dot">${at >= 3 ? "✓" : 2}</span>Writing a cited answer from the top ${state.prefs.topK} abstracts${ov.model ? ` with ${esc(model)}` : ""}</div>`}
      ${`<div class="step ${at >= 4 ? "done" : ""}"><span class="dot">${at >= 4 ? "✓" : 3}</span>Check 1: every cited PMID must be one of those abstracts</div>`}
      ${`<div class="step ${at >= 4 ? "active" : ""}"><span class="dot">4</span>Check 2: ${ov.judge ? esc(prettyModel(ov.judge)) : "a second LLM"} verifies ${ov.checks ? `${ov.checks} sentence–citation pairs` : "each sentence against its sources"}</div>`}
    </div>`;
    if (ov.draft?.sentences) {
      body += `<div class="ov-body" style="margin-top:12px">${ov.draft.sentences.map((s) =>
        `<span class="sent pending">${esc(s.text)}</span>${(s.pmids || []).map((p) => citeChip(p, nums, null, null)).join("")}<span class="vmark wait">…</span> `).join("")}</div>
        <div class="ov-draft-note">Draft: each sentence is being checked against the abstracts it cites.</div>`;
    }
  }
  head += `</div></div>`;
  box.innerHTML = head + (ov.phase === "done" ? `<div class="ov-body">${body}</div>` : body) +
    (foot ? `<div class="ov-foot">${foot}</div>` : "");
}

function detailsTable(r, nums) {
  const rows = r.sentences.filter((s) => s.support_mode !== "abstention").map((s, i) => {
    const per = Object.entries(s.details || {}).map(([p, d]) =>
      `<div>[${nums.get(p) ?? p}] <b>${d.label === "entailed" ? "supported" : d.label === "contradicted" ? "contradicted" : "not supported"}</b> — ${esc(d.reason || "")}</div>`).join("");
    const comb = s.combined_reason ? `<div>Together: <b>${s.support_mode === "combined" ? "supported" : "not supported"}</b> — ${esc(s.combined_reason)}</div>` : "";
    const dropped = s.dropped_pmids?.length ? `<div class="faint">Dropped by Check 1: ${esc(s.dropped_pmids.join(", "))}</div>` : "";
    return `<tr><td>${i + 1}</td><td>${s.supported ? "✓" : s.contradicted ? "✗" : "!"}</td><td>${esc(s.text)}${per || comb || dropped ? `<div class="small muted" style="margin-top:4px">${per}${comb}${dropped}</div>` : ""}</td></tr>`;
  }).join("");
  return `<table class="verify-table"><thead><tr><th>#</th><th></th><th>Sentence and the judge's reason for each citation</th></tr></thead><tbody>${rows}</tbody></table>`;
}

// ------------------------------------------------------------------------------ PubMed side by side
async function loadPubmed(q, seq) {
  const card = $("#pubmed-card");
  card.hidden = false;
  card.innerHTML = `<div class="card-title"><h2>PubMed side by side</h2><a class="btn small" href="${pubmedSearchUrl(q)}" target="_blank" rel="noopener">Open ↗</a></div>
    <div class="muted small"><span class="spinner"></span> Asking PubMed (Best Match) for the same question…</div>`;
  try {
    const data = await api("/api/pubmed", { q, qid: state.qid });
    if (seq !== state.seq) return;
    state.pubmed = data;
    renderPubmed(data);
  } catch (err) {
    if (seq !== state.seq) return;
    card.innerHTML = `<div class="card-title"><h2>PubMed side by side</h2><a class="btn small" href="${pubmedSearchUrl(q)}" target="_blank" rel="noopener">Open ↗</a></div>
      <div class="muted small">PubMed could not be reached (${esc(err.message)}). Use the Open button during the demo.</div>`;
  }
}

function renderPubmed(d) {
  const card = $("#pubmed-card");
  const ours = state.result?.benchmark?.scorecards?.final;
  const goldOn = state.prefs.showGold && d.gold_total > 0;
  let html = `<div class="card-title"><h2>PubMed side by side</h2><a class="btn small" href="${esc(d.url)}" target="_blank" rel="noopener">Open ↗</a></div>`;
  html += `<div class="small muted">PubMed's own ranking (Best Match) for the same text, live from NCBI${d.cached ? " (cached " + esc(d.fetched_at) + ")" : ""}. PubMed searches its 37M+ records; PubLens searches this corpus.</div>`;
  if (!d.count) {
    html += `<div class="ov-error" style="margin-top:10px;background:var(--warn-soft);color:var(--warn)"><b>PubMed found 0 results</b> for this question as typed.
      PubMed requires every mapped term to match, so full natural-language questions often return nothing.</div>`;
  } else {
    html += `<div style="margin:8px 0 4px;font-size:13px"><b>${fmtNum(d.count)}</b> results · top ${d.results.length} shown</div>`;
    if (goldOn) {
      html += `<div class="small" style="margin-bottom:6px">★ Gold articles in the top 10: <b>PubMed ${d.gold_found}</b>` +
        (ours ? ` vs <b>PubLens ${ours["found@10"]}</b>` : "") + ` (of ${d.gold_total})</div>`;
    }
    html += d.results.map((r, i) => `<div class="pm-item${goldOn && r.gold ? " gold" : ""}"><span class="n">${i + 1}</span><div>
      <a href="${pubmedUrl(r.pmid)}" target="_blank" rel="noopener">${esc(r.title || r.pmid)}</a>
      <div class="m">${esc((r.authors || []).join(", "))}${r.journal ? ` · ${esc(r.journal)}` : ""}${r.year ? ` · ${esc(r.year)}` : ""}${goldOn && r.gold ? " · ★ gold" : ""}${r.in_corpus ? " · in PubLens corpus" : ""}</div></div></div>`).join("");
  }
  if (d.query_translation) html += `<details style="margin-top:8px"><summary>How PubMed interpreted the query</summary><div class="qt">${esc(d.query_translation)}</div></details>`;
  card.innerHTML = html;
}

// ------------------------------------------------------------------------------ settings
function openSettings() {
  renderSettings();
  $("#drawer").hidden = false;
}

function seg(name, options, value) {
  return `<div class="seg" data-pref="${name}">${options.map(([v, label, disabled]) =>
    `<button type="button" data-value="${esc(JSON.stringify(v))}" class="${JSON.stringify(v) === JSON.stringify(value) ? "on" : ""}" ${disabled ? "disabled" : ""}>${esc(label)}</button>`).join("")}</div>`;
}

function renderSettings() {
  const p = state.prefs;
  const s = state.status;
  const depthDefault = s.retrieval.rerank_depth;
  const depth = p.rerankDepth ?? depthDefault;
  const yr = s.corpus.year_range;
  const profile = p.profile || s.overview.profile;
  const body = `
    <div class="field"><span class="label">Retrieval method</span>
      ${seg("mode", [["publens", "PubLens (all 4 stages)"], ["hybrid", "Hybrid (RRF)"], ["medcpt", "MedCPT only"], ["bm25", "BM25 only"]], p.mode)}
      <div class="hint">PubLens = BM25 + MedCPT → RRF → cross-encoder, the best pipeline in our evaluation. The others are its earlier stages, for comparison.</div></div>
    <div class="field"><span class="label">Cross-encoder depth</span>
      ${seg("rerankDepth", [[10, "10"], [20, "20"], [30, "30"], [50, "50"], [100, "100"]], depth)}
      <div class="hint">How many fused candidates the cross-encoder re-reads. About 0.2 s each on this laptop's CPU. Default ${depthDefault}.</div></div>
    <div class="field"><span class="label">Results to show</span>${seg("k", [[10, "10"], [20, "20"], [50, "50"]], p.k)}</div>
    ${yr ? `<div class="field"><span class="label">Publication years</span>
      <input type="number" id="year-min" placeholder="${yr[0]}" value="${esc(p.yearMin)}" min="1800" max="2100" style="width:96px"> to
      <input type="number" id="year-max" placeholder="${yr[1]}" value="${esc(p.yearMax)}" min="1800" max="2100" style="width:96px">
      <div class="hint">Corpus covers ${yr[0]}–${yr[1]}. Leave empty for all years.</div></div>` : ""}
    <div class="field"><label class="switch"><input type="checkbox" id="pref-overview" ${p.overview ? "checked" : ""}> AI overview with verification</label></div>
    <div class="field"><span class="label">Overview models</span>
      ${s.profiles.map((pr) => `<label class="profile ${pr.name === profile ? "on" : ""} ${pr.available ? "" : "off"}" data-profile="${esc(pr.name)}">
        <input type="radio" name="profile" value="${esc(pr.name)}" ${pr.name === profile ? "checked" : ""} ${pr.available ? "" : "disabled"} hidden>
        <b>${esc(pr.label)}</b><div>${esc(pr.description)}${pr.available ? "" : ` <span style="color:var(--bad)">(${esc(pr.reason)})</span>`}</div></label>`).join("")}</div>
    <div class="field"><span class="label">Abstracts given to the LLM</span>${seg("topK", [[5, "5"], [8, "8"], [10, "10"]], p.topK)}</div>
    <div class="field"><label class="switch"><input type="checkbox" id="pref-gold" ${p.showGold ? "checked" : ""}> Mark BioASQ gold articles (benchmark questions)</label></div>
    <div class="field"><label class="switch"><input type="checkbox" id="pref-pubmed" ${p.pubmed ? "checked" : ""} ${s.pubmed_compare ? "" : "disabled"}> PubMed side-by-side panel (live NCBI)</label></div>
    <div style="display:flex;gap:8px"><button class="btn primary" id="settings-apply">Apply</button><button class="btn" id="settings-reset">Reset to defaults</button></div>
    <p class="hint muted small" style="margin-top:12px">Retrieval method, depth, years and overview models return to the defaults when the page reloads.</p>`;
  $("#settings-body").innerHTML = body;
  $$("#settings-body .seg").forEach((g) => g.addEventListener("click", (e) => {
    const b = e.target.closest("button[data-value]");
    if (!b || b.disabled) return;
    state.prefs[g.dataset.pref] = JSON.parse(b.dataset.value);
    if (g.dataset.pref === "rerankDepth" && state.prefs.rerankDepth === depthDefault) state.prefs.rerankDepth = null;
    $$("button", g).forEach((x) => x.classList.toggle("on", x === b));
    state.settingsDirty = true;
    savePrefs();
  }));
  $$("#settings-body .profile").forEach((el) => el.addEventListener("click", () => {
    if (el.classList.contains("off")) return;
    state.prefs.profile = el.dataset.profile;
    $$("#settings-body .profile").forEach((x) => x.classList.toggle("on", x === el));
    state.settingsDirty = true;
    savePrefs();
  }));
  const bindCheck = (id, key) => $(id)?.addEventListener("change", (e) => { state.prefs[key] = e.target.checked; state.settingsDirty = true; savePrefs(); });
  bindCheck("#pref-overview", "overview");
  bindCheck("#pref-gold", "showGold");
  bindCheck("#pref-pubmed", "pubmed");
  for (const [id, key] of [["#year-min", "yearMin"], ["#year-max", "yearMax"]]) {
    $(id)?.addEventListener("change", (e) => { state.prefs[key] = e.target.value; state.settingsDirty = true; savePrefs(); });
  }
  $("#settings-apply").addEventListener("click", closePanels);
  $("#settings-reset").addEventListener("click", () => { state.prefs = { ...DEFAULT_PREFS }; savePrefs(); state.settingsDirty = true; renderSettings(); });
}

// ------------------------------------------------------------------------------ how it works
async function openHow() {
  $("#modal").hidden = false;
  $("#how-body").innerHTML = `<div class="muted">Loading…</div>`;
  try { state.evalData = await api("/api/eval"); } catch { state.evalData = {}; }
  const s = state.status;
  const ref = state.evalData?.reference;
  const ev = state.evalData?.corpus;
  const metricsTable = (rows, cols, chosenKey) => {
    const best = Object.fromEntries(cols.map((c) => [c, Math.max(...rows.map((r) => r[c]))]));
    return `<table class="metrics"><thead><tr><th>Pipeline</th>${cols.map((c) => `<th class="num">${c}</th>`).join("")}</tr></thead><tbody>
      ${rows.map((r) => `<tr class="${r[chosenKey] ? "chosen" : ""}"><td>${esc(r.pipeline)}</td>${cols.map((c) =>
        `<td class="num ${r[c] === best[c] ? "best" : ""}">${r[c].toFixed(4)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
  };
  let html = `<div class="how-grid">
    <section><h3>The pipeline</h3>
      <div class="flow">
        <div class="box"><b>Question</b>plain language</div><div class="arrow">→</div>
        <div class="box"><b>① BM25</b>keyword match, top ${fmtNum(s.retrieval.first_stage_depth)}</div>
        <div class="box"><b>② MedCPT</b>semantic match, top ${fmtNum(s.retrieval.first_stage_depth)}</div><div class="arrow">→</div>
        <div class="box"><b>③ RRF</b>fuse both lists, k = ${s.retrieval.rrf_k}</div><div class="arrow">→</div>
        <div class="box accent"><b>④ Cross-encoder</b>re-reads top ${s.retrieval.rerank_depth}</div>
      </div>
      <div class="flow" style="margin-top:8px">
        <div class="box"><b>Top ${s.overview.top_k} abstracts</b>the evidence</div><div class="arrow">→</div>
        <div class="box"><b>Generator LLM</b>3–6 sentences, each cites PMIDs (JSON)</div><div class="arrow">→</div>
        <div class="box"><b>Check 1</b>cited PMID must be one of the ${s.overview.top_k}</div><div class="arrow">→</div>
        <div class="box accent"><b>Check 2: judge LLM</b>different model family; reads each cited abstract</div>
      </div>
      <p>BM25 catches exact terms (gene names, drug names, abbreviations); MedCPT, trained on 255M PubMed search logs, catches meaning when the words differ. Reciprocal rank fusion combines their ranks without calibrating their scores. The MedCPT cross-encoder then reads the question and each top abstract together, which is the most accurate but slowest step, so it only re-scores the top candidates.</p>
    </section>`;
  if (ref?.retrieval) {
    const r = ref.retrieval;
    html += `<section><h3>Why this retrieval pipeline</h3>
      <p>${esc(r.title)}: ${esc(r.dataset)}, ${fmtNum(r.documents)} documents, ${r.queries} queries, ${r.relevant_documents} relevant documents; cross-encoder over ${esc(r.rerank_depth)}.</p>
      ${metricsTable(r.rows, ["nDCG@10", "MRR@10", "Recall@100"], "chosen")}
      <p>${esc(r.conclusion)}</p>${r.note ? `<p class="small">Note: ${esc(r.note)}</p>` : ""}</section>`;
  }
  html += `<section><h3>This corpus: ${esc(s.corpus.name)}</h3>
    <p>${fmtNum(s.corpus.documents)} documents (${fmtNum(s.corpus.with_abstract)} with abstracts), ${s.corpus.benchmark_queries} benchmark questions with gold labels.
    ${esc(s.corpus.manifest?.description || "")}</p>`;
  if (ev) {
    html += `<p>Evaluated on ${ev.queries} benchmark questions (${esc(ev.created)}), cross-encoder depth ${esc(ev.settings.rerank_depth)}:</p>` +
      metricsTable(["BM25", "MedCPT", "RRF", "Cross-encoder"].map((k) => ({ pipeline: k === "Cross-encoder" ? "PubLens (cross-encoder)" : k, ...ev.metrics[k], chosen: k === "Cross-encoder" })),
        ["nDCG@10", "MRR@10", "Recall@100", "P@10"], "chosen");
  } else {
    html += `<p class="small">Run <span class="mono">uv run publens eval</span> to score every stage on this corpus; the table appears here.</p>`;
  }
  html += `</section>`;
  if (ref?.overview) {
    const o = ref.overview;
    html += `<section><h3>Why you can trust the AI overview</h3><p>${esc(o.title)}. Generator: ${esc(o.generator)}; judge: ${esc(o.judge)}; grader: ${esc(o.grader)}.</p>
      <table class="metrics"><tbody>${o.rows.map((r) => `<tr><td>${esc(r.metric)}</td><td class="num">${esc(r.value)}</td></tr>`).join("")}</tbody></table></section>`;
  }
  html += `<section><h3>Running configuration</h3><table class="metrics"><tbody>
    <tr><td>Models</td><td>${esc(s.models.query)}, ${esc(s.models.article)}, ${esc(s.models.cross)}</td></tr>
    <tr><td>Hardware</td><td>${esc(s.device)} · ${s.threads} threads · ${esc(s.precision)}</td></tr>
    <tr><td>Depths</td><td>first stage ${fmtNum(s.retrieval.first_stage_depth)} each · RRF k ${s.retrieval.rrf_k} · cross-encoder ${s.retrieval.rerank_depth}</td></tr>
    <tr><td>Overview profile</td><td>${esc((s.profiles.find((p) => p.name === (state.prefs.profile || s.overview.profile)) || {}).label || "")}</td></tr>
    <tr><td>Corpus folder</td><td class="mono">${esc(s.corpus.path)}</td></tr>
    <tr><td>Index</td><td class="mono">${esc(s.index.dir)}</td></tr>
    </tbody></table><p class="small">API documentation: <a href="/api/docs" target="_blank">/api/docs</a></p></section></div>`;
  $("#how-body").innerHTML = html;
}

boot();
