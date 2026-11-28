"""Faithfulness metrics over a run (Results Table 4 in the report).

Definitions (sentences = non-abstention sentences of answerable overviews):
  sentence_support_rate  share of sentences supported by their citations
                         (an ALCE-style "citation recall" at sentence level)
  citation_precision     share of (sentence, valid citation) pairs whose abstract entails it
  dropped_citation_rate  share of all LLM citations that failed Check 1 (not among the given
                         abstracts) = invented or out-of-context PMIDs
  uncited_sentence_rate  sentences with no valid citation at all
  contradicted_rate      sentences where a cited abstract contradicts the sentence
  fully_supported_rate   overviews in which every sentence is supported
  gold_citation_rate     valid citations that point to a BioASQ gold article (evidence relevance)
"""
from __future__ import annotations

import json
from pathlib import Path

from ..verify.verifier import relabel
from .stats import bootstrap_ci, mean, median, safe_div


def load_results(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _scored_sentences(result: dict) -> list[dict]:
    if not result.get("answerable", True):
        return []
    return [s for s in result.get("sentences", []) if s.get("support_mode") != "abstention"]


def _support_rate(results: list[dict]) -> float | None:
    sents = [s for r in results for s in _scored_sentences(r)]
    return safe_div(sum(s["supported"] for s in sents), len(sents))


def _citation_precision(results: list[dict]) -> float | None:
    labels = [d["label"] for r in results for s in _scored_sentences(r)
              for d in (s.get("details") or {}).values()]
    return safe_div(sum(lab == "entailed" for lab in labels), len(labels))


def compute_metrics(results: list[dict], questions: dict | None = None,
                    threshold: float | None = None, contradiction_threshold: float | None = None,
                    n_boot: int = 1000, seed: int = 0) -> dict:
    """questions: optional {qid: QuestionRecord or dict with gold_pmids}."""
    if threshold is not None:
        results = [relabel(r, threshold, contradiction_threshold) for r in results]
    n = len(results)
    answerable = [r for r in results if r.get("answerable", True)]
    sents = [s for r in answerable for s in _scored_sentences(r)]
    raw_cites = sum(len(s.get("raw_pmids") or []) for s in sents)
    dropped = sum(len(s.get("dropped_pmids") or []) for s in sents)
    pairs = [d for s in sents for d in (s.get("details") or {}).values()]

    m: dict = {
        "n_questions": n,
        "n_answerable": len(answerable),
        "abstention_rate": safe_div(n - len(answerable), n),
        "n_sentences": len(sents),
        "sentences_per_overview": safe_div(len(sents), len(answerable)),
        "citations_per_sentence": safe_div(sum(len(s.get("pmids") or []) for s in sents), len(sents)),
        "sentence_support_rate": safe_div(sum(s["supported"] for s in sents), len(sents)),
        "supported_single_rate": safe_div(sum(s.get("support_mode") == "single" for s in sents), len(sents)),
        "supported_combined_rate": safe_div(sum(s.get("support_mode") == "combined" for s in sents), len(sents)),
        "citation_precision": safe_div(sum(d["label"] == "entailed" for d in pairs), len(pairs)),
        "n_citation_pairs": len(pairs),
        "uncited_sentence_rate": safe_div(sum(s.get("support_mode") == "uncited" for s in sents), len(sents)),
        "contradicted_rate": safe_div(sum(bool(s.get("contradicted")) for s in sents), len(sents)),
        "raw_citations": raw_cites,
        "dropped_citations": dropped,
        "dropped_citation_rate": safe_div(dropped, raw_cites),
        "overviews_with_dropped_rate": safe_div(sum(bool(r.get("dropped_pmids")) for r in answerable), len(answerable)),
        "fully_supported_rate": safe_div(
            sum(all(s["supported"] for s in _scored_sentences(r)) and bool(_scored_sentences(r))
                for r in answerable), len(answerable)),
        "disagreement_noted_rate": safe_div(sum(bool(r.get("notes_disagreement")) for r in answerable), len(answerable)),
        "parse_fallback_rate": safe_div(sum((r.get("meta") or {}).get("parse_mode") not in ("json", None)
                                            for r in results), n),
        "error_rate": safe_div(sum(bool((r.get("meta") or {}).get("error")) for r in results), n),
    }

    # Uncertainty: resample whole overviews (sentences of one overview are correlated).
    m["sentence_support_rate_ci95"] = bootstrap_ci(answerable, _support_rate, n_boot=n_boot, seed=seed)
    m["citation_precision_ci95"] = bootstrap_ci(answerable, _citation_precision, n_boot=n_boot, seed=seed)

    # Evidence relevance against BioASQ gold articles.
    if questions:
        def gold_of(qid):
            q = questions.get(str(qid))
            if q is None:
                return None
            g = q.gold_pmids if hasattr(q, "gold_pmids") else q.get("gold_pmids")
            return set(g or []) or None
        cited_gold, cited_all, any_gold, n_with_gold, given_gold, given_all = 0, 0, 0, 0, 0, 0
        for r in answerable:
            gold = gold_of(r.get("qid"))
            if not gold:
                continue
            n_with_gold += 1
            cited = {p for s in _scored_sentences(r) for p in s.get("pmids") or []}
            cited_all += len(cited)
            cited_gold += len(cited & gold)
            any_gold += bool(cited & gold)
            given = set(r.get("given_pmids") or [])
            given_all += len(given)
            given_gold += len(given & gold)
        m["gold_citation_rate"] = safe_div(cited_gold, cited_all)
        m["overview_cites_gold_rate"] = safe_div(any_gold, n_with_gold)
        m["given_gold_rate"] = safe_div(given_gold, given_all)

    # Repair pass: first-pass vs final.
    repaired = [r for r in results if (r.get("meta") or {}).get("repair")]
    if repaired:
        first = [r["meta"]["repair"].get("first_pass_support_rate") for r in repaired]
        m["repair_n_triggered"] = len(repaired)
        m["repair_first_pass_support_rate_mean"] = mean(first)
        m["repair_final_support_rate_mean"] = mean([r.get("support_rate") for r in repaired])

    metas = [r.get("meta") or {} for r in results]
    timings = [mt.get("timings") or {} for mt in metas]
    m["latency_total_s_median"] = median([t.get("total_s") for t in timings])
    m["latency_llm_s_median"] = median([t.get("llm_s") for t in timings])
    m["latency_verify_s_median"] = median([t.get("verify_s") for t in timings])
    m["llm_cached_rate"] = safe_div(sum(bool(mt.get("llm_cached")) for mt in metas), n)
    m["total_tokens"] = sum((mt.get("usage") or {}).get("total_tokens", 0) or 0 for mt in metas)
    m["config"] = metas[0].get("config") if metas else None
    if threshold is not None:
        m["threshold_override"] = threshold
    return m


_TABLE_ROWS = [
    ("n_questions", "Questions", "int"),
    ("abstention_rate", "Abstained (no answer in abstracts)", "pct"),
    ("sentences_per_overview", "Sentences per overview", "float"),
    ("sentence_support_rate", "Sentences supported by their citations", "pct"),
    ("citation_precision", "Citations whose abstract entails the sentence", "pct"),
    ("supported_combined_rate", "Sentences supported only by combining citations", "pct"),
    ("uncited_sentence_rate", "Sentences without a valid citation", "pct"),
    ("contradicted_rate", "Sentences contradicted by a cited abstract", "pct"),
    ("dropped_citation_rate", "Citations dropped by Check 1 (not among given abstracts)", "pct"),
    ("fully_supported_rate", "Overviews with every sentence supported", "pct"),
    ("disagreement_noted_rate", "Overviews that note disagreement", "pct"),
    ("gold_citation_rate", "Citations pointing to BioASQ gold articles", "pct"),
    ("latency_total_s_median", "Median seconds per question", "float"),
]


def metrics_to_markdown(m: dict, title: str = "WS3 faithfulness metrics") -> str:
    def fmt(v, kind):
        if v is None:
            return "-"
        if kind == "pct":
            return f"{100 * v:.1f}%"
        if kind == "int":
            return str(v)
        return f"{v:.2f}"
    lines = [f"### {title}", "", "| Metric | Value |", "|---|---|"]
    for key, label, kind in _TABLE_ROWS:
        if key not in m:
            continue
        value = fmt(m[key], kind)
        ci = m.get(f"{key}_ci95")
        if ci and kind == "pct":
            value += f" (95% CI {100 * ci[0]:.1f}-{100 * ci[1]:.1f})"
        lines.append(f"| {label} | {value} |")
    cfg = m.get("config") or {}
    if cfg:
        lines += ["", "Config: " + ", ".join(f"{k}={v}" for k, v in cfg.items())]
    return "\n".join(lines)


def compare_runs(named_results: dict[str, list[dict]], questions: dict | None = None,
                 keys: list[str] | None = None) -> str:
    """Side-by-side table for experiments (one column per run)."""
    keys = keys or [k for k, _, _ in _TABLE_ROWS]
    labels = {k: (lab, kind) for k, lab, kind in _TABLE_ROWS}
    computed = {name: compute_metrics(res, questions, n_boot=200) for name, res in named_results.items()}
    names = list(computed)
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        lab, kind = labels.get(k, (k, "float"))
        cells = []
        for name in names:
            v = computed[name].get(k)
            if v is None:
                cells.append("-")
            elif kind == "pct":
                cells.append(f"{100 * v:.1f}%")
            elif kind == "int":
                cells.append(str(v))
            else:
                cells.append(f"{v:.2f}")
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
