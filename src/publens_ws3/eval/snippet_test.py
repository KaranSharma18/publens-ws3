"""Verifier sanity test built from BioASQ snippets (no human labeling needed).

Every BioASQ snippet is a sentence copied from an abstract, so:
    positive  = (snippet, its own abstract)            -> verifier should say supported
    negative  = (snippet, an abstract from another question) -> should say not supported
Optional, with an LLM (--perturb):
    paraphrase  = the snippet reworded                  -> should still be supported
    perturbed   = the snippet with a reversed effect / changed number -> should NOT be supported
Verbatim positives are easy; paraphrases and perturbed negatives are the real test.
Use this on DEV questions to choose the threshold.
"""
from __future__ import annotations

import random

from ..parse import extract_json_object
from ..prompts import build_perturb_messages
from .stats import binary_report, roc_auc
from .threshold import best_threshold, sweep


def build_snippet_pairs(records, store, n_pos: int = 100, seed: int = 42,
                        perturb_llm=None, max_snippet_chars: int = 600) -> tuple[list[dict], dict]:
    """records: QuestionRecord list (need snippets + gold_pmids). store: PubMedClient or
    JsonAbstractStore. Returns (pairs, hits_by_pmid)."""
    rng = random.Random(seed)
    candidates = []
    for rec in records:
        for sn in rec.snippets:
            if (sn.get("begin_section") == "abstract" and sn.get("end_section") in (None, "abstract")
                    and sn.get("pmid") and 20 <= len(sn.get("text", "")) <= max_snippet_chars):
                candidates.append((rec.id, sn["pmid"], sn["text"]))
    rng.shuffle(candidates)
    # one snippet per (question, pmid) keeps the set diverse
    seen, positives = set(), []
    for qid, pmid, text in candidates:
        if (qid, pmid) not in seen:
            seen.add((qid, pmid))
            positives.append((qid, pmid, text))
    pmids_by_q: dict[str, list[str]] = {}
    for rec in records:
        pmids_by_q[rec.id] = list(rec.gold_pmids)
    needed = {p for _, p, _ in positives[: n_pos * 2]}
    for rec in records:
        needed.update(rec.gold_pmids[:3])
    hits = {h.pmid: h for h in store.get_hits(sorted(needed))}

    pairs: list[dict] = []
    for qid, pmid, text in positives:
        if len([p for p in pairs if p["kind"] == "verbatim"]) >= n_pos:
            break
        if pmid not in hits:
            continue
        pairs.append({"kind": "verbatim", "label": True, "qid": qid, "pmid": pmid,
                      "hypothesis": text})
        others = [p for q, ps in pmids_by_q.items() if q != qid for p in ps
                  if p in hits and p not in pmids_by_q.get(qid, [])]
        if others:
            pairs.append({"kind": "other_question", "label": False, "qid": qid,
                          "pmid": rng.choice(others), "hypothesis": text})
        if perturb_llm is not None:
            reply = perturb_llm.complete(build_perturb_messages(text))
            obj = extract_json_object(reply.text) or {}
            if obj.get("paraphrase"):
                pairs.append({"kind": "paraphrase", "label": True, "qid": qid, "pmid": pmid,
                              "hypothesis": str(obj["paraphrase"])})
            if obj.get("contradiction"):
                pairs.append({"kind": "perturbed", "label": False, "qid": qid, "pmid": pmid,
                              "hypothesis": str(obj["contradiction"])})
    return pairs, hits


def run_snippet_test(pairs: list[dict], hits_by_pmid: dict, verifier) -> dict:
    items = [(p["hypothesis"], verifier.candidates(hits_by_pmid[p["pmid"]])) for p in pairs]
    scored = verifier.score_max(items)
    for p, (ent, con, prem) in zip(pairs, scored):
        p["entailment"], p["contradiction"], p["best_window"] = ent, con, prem
    t = verifier.cfg.threshold
    labels = [p["label"] for p in pairs]
    scores = [p["entailment"] for p in pairs]
    report = {"n_pairs": len(pairs), "threshold": t,
              "overall": binary_report([s >= t for s in scores], labels),
              "roc_auc": roc_auc(scores, labels), "by_kind": {}}
    for kind in sorted({p["kind"] for p in pairs}):
        sub = [p for p in pairs if p["kind"] == kind]
        correct = sum((p["entailment"] >= t) == p["label"] for p in sub)
        report["by_kind"][kind] = {"n": len(sub), "accuracy": correct / len(sub),
                                   "mean_entailment": sum(p["entailment"] for p in sub) / len(sub)}
    rows = sweep(scores, labels)
    report["sweep"] = rows
    report["best_f1"] = best_threshold(rows, "f1")
    report["best_f1_at_precision_0.9"] = best_threshold(rows, "f1", min_precision=0.9)
    return report


def snippet_report_markdown(report: dict) -> str:
    o = report["overall"]

    def f(v):
        return "-" if v is None else f"{v:.3f}"
    lines = ["### Verifier sanity test (BioASQ snippets)", "",
             f"Pairs: {report['n_pairs']}, threshold {report['threshold']}", "",
             "| Pair type | n | Accuracy | Mean entailment |", "|---|---|---|---|"]
    for kind, r in report["by_kind"].items():
        lines.append(f"| {kind} | {r['n']} | {r['accuracy']:.3f} | {r['mean_entailment']:.3f} |")
    lines += ["", f"Overall precision {f(o['precision'])}, recall {f(o['recall'])}, "
                  f"F1 {f(o['f1'])}, ROC AUC {f(report['roc_auc'])}"]
    best = report.get("best_f1")
    if best:
        lines.append(f"Best-F1 threshold on this set: {best['threshold']:.2f} "
                     f"(F1 {best['f1']:.3f}, precision {f(best['precision'])}, recall {f(best['recall'])})")
    return "\n".join(lines)
