"""A self-contained HTML report of a run, for checking by eye that the system works.

    uv run ws3 report --results results/dev.jsonl --questions data/dev_questions.json --out results/dev_report.html

For every question it shows: the question (and the gold answer when the questions file has
one), every abstract the generator was given, the overview it wrote, each sentence's citations
with the judge's verdict and reason, citations dropped by Check 1, and the raw LLM reply.
No external files or scripts: open the .html in any browser.
"""
from __future__ import annotations

import json
from html import escape

CSS = """
:root{--bg:#fafaf9;--card:#fff;--ink:#1c1917;--muted:#57534e;--line:#e7e5e4;--accent:#1d4ed8;
--ok-bg:#dcfce7;--ok:#166534;--no-bg:#fef3c7;--no:#92400e;--bad-bg:#fee2e2;--bad:#991b1b;
--na-bg:#e7e5e4;--na:#44403c;--code:#f5f5f4}
@media (prefers-color-scheme:dark){:root{--bg:#0c0a09;--card:#1c1917;--ink:#f5f5f4;--muted:#a8a29e;
--line:#292524;--accent:#93c5fd;--ok-bg:#14532d;--ok:#bbf7d0;--no-bg:#78350f;--no:#fde68a;
--bad-bg:#7f1d1d;--bad:#fecaca;--na-bg:#292524;--na:#d6d3d1;--code:#0c0a09}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1000px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:19px;margin:0 0 8px}h3{font-size:15px;margin:20px 0 8px;
text-transform:uppercase;letter-spacing:.04em;color:var(--muted)}
a{color:var(--accent)}
.muted{color:var(--muted)}.small{font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:16px 0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:16px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.stat b{display:block;font-size:22px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top}
.wrap{overflow-x:auto}
.badge{display:inline-block;font-size:12px;font-weight:600;padding:1px 8px;border-radius:999px;white-space:nowrap}
.ok{background:var(--ok-bg);color:var(--ok)}.no{background:var(--no-bg);color:var(--no)}
.bad{background:var(--bad-bg);color:var(--bad)}.na{background:var(--na-bg);color:var(--na)}
ol.sents{padding-left:22px;margin:0}ol.sents>li{margin:0 0 14px}
.verdicts{list-style:none;padding:0;margin:6px 0 0;font-size:14px}
.verdicts li{margin:3px 0;padding-left:10px;border-left:3px solid var(--line)}
.gold{border-left:4px solid var(--accent)}
details{border:1px solid var(--line);border-radius:8px;padding:8px 12px;margin:8px 0;background:var(--card)}
summary{cursor:pointer}
pre{white-space:pre-wrap;word-break:break-word;background:var(--code);padding:10px;border-radius:6px;font-size:13px;margin:8px 0 0}
.chip{font-family:ui-monospace,Consolas,monospace;font-size:13px}
"""


def _e(x) -> str:
    return escape("" if x is None else str(x))


def _status(s: dict) -> tuple[str, str]:
    mode = s.get("support_mode")
    if mode == "abstention":
        return "na", "Abstention"
    if mode == "uncited":
        return "bad", "No valid citation"
    if s.get("supported"):
        return "ok", "Supported" + (" (cited abstracts together)" if mode == "combined" else "")
    if s.get("contradicted"):
        return "bad", "Contradicted"
    return "no", "Not supported"


LABELS = {"entailed": ("ok", "supported"), "contradicted": ("bad", "contradicted"),
          "not_entailed": ("no", "not supported")}


def _pubmed(pmid: str) -> str:
    return f'<a href="https://pubmed.ncbi.nlm.nih.gov/{_e(pmid)}/" target="_blank" rel="noopener">PubMed</a>'


def _sentence_html(r: dict, s: dict) -> str:
    cls, label = _status(s)
    qid = _e(r.get("qid") or "q")
    chips = " ".join(f'<a class="chip" href="#{qid}-{_e(p)}">[PMID {_e(p)}]</a>'
                     for p in s.get("pmids") or [])
    items = []
    for p, d in (s.get("details") or {}).items():
        c, lab = LABELS.get(d.get("label"), ("na", d.get("label", "?")))
        reason = d.get("reason") or ""
        items.append(f'<li><span class="chip">PMID {_e(p)}</span> <span class="badge {c}">{lab}</span>'
                     + (f' <span class="muted">{_e(reason)}</span>' if reason else "") + "</li>")
    if s.get("combined_entailment") is not None:
        ok = (s.get("combined_entailment") or 0) >= 0.5
        items.append(f'<li>All cited abstracts together: <span class="badge {"ok" if ok else "no"}">'
                     f'{"supported" if ok else "not supported"}</span>'
                     + (f' <span class="muted">{_e(s.get("combined_reason"))}</span>'
                        if s.get("combined_reason") else "") + "</li>")
    for p in s.get("dropped_pmids") or []:
        items.append(f'<li><span class="chip">PMID {_e(p)}</span> <span class="badge bad">dropped</span> '
                     '<span class="muted">cited by the LLM but not among the abstracts it was given '
                     '(Check 1)</span></li>')
    return (f'<li><span class="badge {cls}">{label}</span> {_e(s.get("text"))} {chips}'
            + (f'<ul class="verdicts">{"".join(items)}</ul>' if items else "") + "</li>")


def _gold_html(q) -> str:
    if q is None:
        return ""
    parts = []
    if getattr(q, "type", ""):
        parts.append(f'<div class="small muted">Question type: {_e(q.type)}</div>')
    ideal = q.ideal_answer
    if isinstance(ideal, list):
        ideal = ideal[0] if ideal else None
    if ideal:
        parts.append(f"<div><b>Reference answer:</b> {_e(ideal)}</div>")
    if q.exact_answer not in (None, "", []):
        exact = q.exact_answer if isinstance(q.exact_answer, str) else json.dumps(q.exact_answer)
        parts.append(f"<div><b>Exact answer:</b> {_e(exact)}</div>")
    if q.gold_pmids:
        parts.append(f'<div class="small"><b>Gold PMIDs:</b> <span class="chip">'
                     f'{_e(", ".join(q.gold_pmids))}</span></div>')
    if not parts:
        return ""
    return ('<div class="card gold"><div class="small muted">From the questions file '
            "(not shown to the LLM)</div>" + "".join(parts) + "</div>")


GRADE_LABELS = {"agrees": ("ok", "Agrees with expert"),
                "partially_agrees": ("no", "Partly agrees with expert"),
                "disagrees": ("bad", "Disagrees with expert"),
                "no_answer": ("na", "No answer given")}


def _grade_html(r: dict) -> str:
    g = r.get("expert_grade")
    if not g:
        return ""
    if not g.get("agreement"):
        return f'<div class="card small muted">Expert comparison not available: {_e(g.get("error"))}</div>'
    cls, label = GRADE_LABELS.get(g["agreement"], ("na", g["agreement"]))
    parts = [f'<div><span class="badge {cls}">{label}</span> <span class="muted">{_e(g.get("reason"))}</span></div>']
    if g.get("yesno_correct") is not None:
        ok = g["yesno_correct"]
        parts.append(f'<div class="small">Yes/no: ours <b>{_e(g.get("system_yesno"))}</b>, expert '
                     f'<b>{_e(g.get("expert_yesno"))}</b> <span class="badge {"ok" if ok else "bad"}">'
                     f'{"match" if ok else "mismatch"}</span></div>')
    ex = g.get("system_exact")
    if ex not in (None, "", []):
        shown = ", ".join(map(str, ex)) if isinstance(ex, list) else str(ex)
        parts.append(f'<div class="small"><b>Our exact answer (extracted):</b> {_e(shown)}</div>')
    m = g.get("metrics") or {}
    scores = []
    if "factoid_strict" in m:
        scores.append(f"factoid strict {'yes' if m['factoid_strict'] else 'no'}, "
                      f"lenient {'yes' if m['factoid_lenient'] else 'no'}, RR {m['factoid_rr']:.2f}")
    if m.get("list_f1") is not None:
        scores.append(f"list P {m['list_precision']:.2f} / R {m['list_recall']:.2f} / F1 {m['list_f1']:.2f}")
    if "rouge2_f1" in m:
        scores.append(f"ROUGE-2 F1 {m['rouge2_f1']:.2f}, ROUGE-SU4 F1 {m['rougesu4_f1']:.2f}")
    if scores:
        parts.append(f'<div class="small muted">BioASQ metrics: {_e(" · ".join(scores))}</div>')
    for key, title in (("wrong_points", "Conflicts with the expert"),
                       ("missing_points", "Missing expert points"),
                       ("correct_points", "Matches the expert on")):
        items = g.get(key) or []
        if items:
            parts.append(f'<div class="small"><b>{title}:</b><ul class="verdicts">'
                         + "".join(f"<li>{_e(x)}</li>" for x in items) + "</ul></div>")
    return ('<div class="card gold"><div class="small muted">Our answer compared with the expert '
            f'answer (grader: {_e(g.get("grader"))})</div>' + "".join(parts) + "</div>")


def _needs_review(r: dict) -> list[str]:
    why = []
    g = r.get("expert_grade") or {}
    if g.get("agreement") in ("partially_agrees", "disagrees"):
        why.append(GRADE_LABELS[g["agreement"]][1].lower())
    if g.get("yesno_correct") is False:
        why.append("yes/no mismatch")
    sents = r.get("sentences") or []
    if any(not s.get("supported") and s.get("support_mode") != "abstention" for s in sents):
        why.append("unsupported sentence")
    if any(s.get("dropped_pmids") for s in sents):
        why.append("dropped citation")
    return why


def _evidence_html(r: dict, q) -> str:
    qid = _e(r.get("qid") or "q")
    cited_by: dict[str, list[int]] = {}
    for i, s in enumerate(r.get("sentences") or [], 1):
        for p in s.get("pmids") or []:
            cited_by.setdefault(p, []).append(i)
    gold = set(q.gold_pmids) if q is not None else set()
    out = []
    for h in r.get("evidence") or []:
        p = str(h.get("pmid"))
        tags = []
        if p in cited_by:
            tags.append(f'<span class="badge ok">cited by sentence {", ".join(map(str, cited_by[p]))}</span>')
        else:
            tags.append('<span class="badge na">not cited</span>')
        if p in gold:
            tags.append('<span class="badge na">gold</span>')
        year = f" ({_e(h.get('year'))})" if h.get("year") else ""
        out.append(f'<details id="{qid}-{_e(p)}"{" open" if p in cited_by else ""}><summary>'
                   f'<span class="chip">PMID {_e(p)}</span>{year} {" ".join(tags)}<br>'
                   f'<b>{_e(h.get("title"))}</b></summary>'
                   f'<p>{_e(h.get("abstract"))}</p><div class="small">{_pubmed(p)}</div></details>')
    return "".join(out) or '<p class="muted">No abstracts were given.</p>'


def _question_html(r: dict, q) -> str:
    qid = r.get("qid") or "q"
    sents = r.get("sentences") or []
    rate = r.get("support_rate")
    meta = r.get("meta") or {}
    head = (f'<section class="card" id="{_e(qid)}"><div class="small muted">{_e(qid)}</div>'
            f'<h2>{_e(r.get("question"))}</h2>'
            f'<div class="small muted">{len(sents)} sentences · supported '
            f'{"n/a" if rate is None else f"{rate:.0%}"} · {len(r.get("evidence") or [])} abstracts given'
            + (" · the LLM said the abstracts do not answer it" if r.get("answerable") is False else "")
            + "</div>")
    why = _needs_review(r)
    if why:
        head += f'<div class="small"><span class="badge bad">Review</span> {_e(", ".join(why))}</div>'
    body = [head, _gold_html(q), _grade_html(r),
            "<h3>Overview written by the LLM, with the judge's verdicts</h3>",
            '<ol class="sents">' + "".join(_sentence_html(r, s) for s in sents) + "</ol>",
            f"<h3>Abstracts given to the LLM ({len(r.get('evidence') or [])})</h3>",
            _evidence_html(r, q),
            "<details><summary>Raw LLM reply</summary><pre>" + _e(r.get("raw_output")) + "</pre></details>"]
    if meta:
        body.append("<details><summary>Run details (models, settings, timings)</summary><pre>"
                    + _e(json.dumps(meta, indent=2)) + "</pre></details>")
    body.append('<div class="small"><a href="#top">Back to top</a></div></section>')
    return "".join(body)


def build_report(results: list[dict], questions: dict | None = None, title: str = "") -> str:
    questions = questions or {}
    scored = [s for r in results for s in r.get("sentences") or []
              if s.get("support_mode") != "abstention"]
    supported = sum(bool(s.get("supported")) for s in scored)
    contradicted = sum(bool(s.get("contradicted")) for s in scored)
    uncited = sum(s.get("support_mode") == "uncited" for s in scored)
    dropped = sum(len(s.get("dropped_pmids") or []) for r in results for s in r.get("sentences") or [])
    cfg = ((results[0].get("meta") or {}).get("config") or {}) if results else {}
    judge = cfg.get("judge_model") or cfg.get("scorer") or "?"
    stats = [("Questions", len(results)),
             ("Sentences supported", f"{supported}/{len(scored)}"
              + (f" ({supported / len(scored):.0%})" if scored else "")),
             ("Contradicted", contradicted), ("Without a valid citation", uncited),
             ("Citations dropped (Check 1)", dropped)]
    grades = [r.get("expert_grade") or {} for r in results]
    graded = [g for g in grades if g.get("agreement")]
    if graded:
        agree = sum(g["agreement"] == "agrees" for g in graded)
        stats.append(("Agrees with expert", f"{agree}/{len(graded)} ({agree / len(graded):.0%})"))
        yn = [g for g in graded if g.get("yesno_correct") is not None]
        if yn:
            ok = sum(g["yesno_correct"] for g in yn)
            stats.append(("Yes/no correct", f"{ok}/{len(yn)} ({ok / len(yn):.0%})"))
    stats.append(("Questions to review", sum(bool(_needs_review(r)) for r in results)))
    rows = []
    for r in results:
        sents = r.get("sentences") or []
        n_ok = sum(bool(s.get("supported")) for s in sents)
        flags = []
        if any(s.get("contradicted") for s in sents):
            flags.append('<span class="badge bad">contradicted</span>')
        if any(s.get("dropped_pmids") for s in sents):
            flags.append('<span class="badge bad">dropped citation</span>')
        if r.get("answerable") is False:
            flags.append('<span class="badge na">abstained</span>')
        g = r.get("expert_grade") or {}
        if g.get("agreement"):
            c, lab = GRADE_LABELS.get(g["agreement"], ("na", g["agreement"]))
            flags.insert(0, f'<span class="badge {c}">{_e(lab.replace(" with expert", ""))}</span>')
        if g.get("yesno_correct") is False:
            flags.append('<span class="badge bad">yes/no wrong</span>')
        rows.append(f'<tr><td class="chip">{_e(r.get("qid"))}</td><td><a href="#{_e(r.get("qid") or "q")}">'
                    f'{_e(r.get("question"))}</a></td><td>{n_ok}/{len(sents)}</td><td>{" ".join(flags)}</td></tr>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{_e(title or "WS3 run report")}</title>
<style>{CSS}</style></head><body><main id="top">
<h1>{_e(title or "WS3 run report")}</h1>
<div class="muted small">Generator: <b>{_e(cfg.get("llm_model", "?"))}</b> · Judge: <b>{_e(judge)}</b>
· prompt {_e(cfg.get("prompt_version", "?"))} · top {_e(cfg.get("top_k", "?"))} abstracts</div>
<div class="stats">{"".join(f'<div class="stat"><span class="small muted">{_e(k)}</span><b>{_e(v)}</b></div>' for k, v in stats)}</div>
<div class="card small"><b>How to read this.</b> Each sentence carries the judge's verdict:
<span class="badge ok">Supported</span> the cited abstract backs it,
<span class="badge no">Not supported</span> it says more than the abstract does,
<span class="badge bad">Contradicted</span> the abstract says otherwise.
To check the system, open the cited abstract (click the PMID) and decide yourself whether the
judge got it right. To record your decisions, use <code>ws3 audit-export</code>.
When the run was graded (<code>ws3 grade</code>), each question also shows how our answer compares
with the BioASQ expert answer. Questions marked <span class="badge bad">Review</span> disagree with
the expert, have an unsupported sentence, or cited a PMID they were not given.</div>
<div class="card wrap"><table><thead><tr><th>ID</th><th>Question</th><th>Supported</th><th>Flags</th></tr></thead>
<tbody>{"".join(rows)}</tbody></table></div>
{"".join(_question_html(r, questions.get(str(r.get("qid")))) for r in results)}
</main></body></html>"""
