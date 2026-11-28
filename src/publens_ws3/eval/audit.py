"""The independent human audit of the LLM-judge verifier (the professor's third request).

export_audit()  samples (sentence, cited abstract) pairs from a run, stratified by the
                verifier's verdict, and writes BLIND annotation sheets (no verdicts in them):
                    annotator_A.csv, annotator_B.csv   <- give these to the annotators
                    audit_key.csv                      <- keep; never share before labeling
                    audit_population.json              <- verdict mix of the whole run
                    AUDIT_GUIDELINES.md                <- labeling instructions
score_audit()   reads the filled sheets and reports inter-annotator agreement (Cohen's kappa),
                the verifier's precision/recall against people, and a corrected estimate of
                how many citations are really supported.
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from .stats import binary_report, bootstrap_ci, cohen_kappa, roc_auc
from .threshold import sweep

LABELS = ("supported", "partial", "not")
_LABEL_MAP = {
    "s": "supported", "supported": "supported", "yes": "supported", "y": "supported",
    "1": "supported", "full": "supported", "fully supported": "supported",
    "p": "partial", "partial": "partial", "partially": "partial",
    "partially supported": "partial", "0.5": "partial",
    "n": "not", "not": "not", "no": "not", "0": "not", "unsupported": "not",
    "not supported": "not", "contradicted": "not",
}
SHEET_COLUMNS = ["pair_id", "question", "sentence", "pmid", "title", "abstract", "label", "notes"]
KEY_COLUMNS = ["pair_id", "qid", "sentence_index", "pmid", "stratum", "verifier_label",
               "verifier_entailment", "verifier_contradiction", "in_overlap", "assigned_to"]

GUIDELINES = """# Audit guidelines: does the cited abstract support the sentence?

You will see a question, one sentence from an AI-written answer, and ONE abstract that the
sentence cites. Judge only this: **does this abstract, on its own, support this sentence?**

Write one label in the `label` column:

| Label | Use it when |
|---|---|
| **S** (supported) | Everything the sentence claims is stated in, or directly follows from, the abstract. |
| **P** (partial) | Part of the sentence is supported, but some detail is not (e.g. a number, population, direction, or strength of the claim). |
| **N** (not supported) | The abstract does not say this, says something different, or contradicts it. |

Rules
1. Use only the abstract shown. Do not use your own medical knowledge, even if the sentence is true.
2. Hedging matters: "associated with" is not the same as "causes"; "may reduce" is not "reduces".
3. Populations and numbers matter: "adults with type 2 diabetes" is not "all patients"; 31% is not 60%.
4. If the sentence combines facts and only some are in this abstract, label P.
5. Do not look at any other annotator's sheet or at the system's output. Work alone.
6. Use `notes` for anything unclear (one short phrase is enough).

Expect about 1 minute per row. {n_overlap} of your rows also appear (in a different order) on
the other annotator's sheet; they measure agreement between annotators, so label them as
carefully as the rest.
"""


def normalize_label(value) -> str | None:
    if value is None:
        return None
    key = str(value).strip().lower()
    if not key:
        return None
    if key not in _LABEL_MAP:
        raise ValueError(f"Unknown audit label '{value}'. Use S, P or N.")
    return _LABEL_MAP[key]


def collect_pairs(results: list[dict]) -> list[dict]:
    pairs = []
    for r in results:
        if not r.get("answerable", True):
            continue
        evidence = {e["pmid"]: e for e in r.get("evidence") or []}
        for s in r.get("sentences", []):
            if s.get("support_mode") in ("abstention", "uncited"):
                continue
            for pmid, d in (s.get("details") or {}).items():
                ev = evidence.get(pmid, {})
                pairs.append({
                    "qid": r.get("qid"), "question": r.get("question"),
                    "sentence_index": s.get("index"), "sentence": s.get("text"),
                    "pmid": pmid, "title": ev.get("title", ""),
                    "abstract": ev.get("abstract", ""), "verifier_label": d["label"],
                    "verifier_entailment": d["entailment"],
                    "verifier_contradiction": d["contradiction"],
                })
    return pairs


def _write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    # utf-8-sig so Excel on Windows shows special characters correctly
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def export_audit(results: list[dict], out_dir: str | Path, n: int = 150, n_overlap: int = 50,
                 seed: int = 42, annotators: tuple[str, ...] = ("A", "B")) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = collect_pairs(results)
    if not pairs:
        raise ValueError("No (sentence, citation) pairs found in the results.")
    rng = random.Random(seed)
    pos = [p for p in pairs if p["verifier_label"] == "entailed"]
    neg = [p for p in pairs if p["verifier_label"] != "entailed"]
    want_pos = min(len(pos), n // 2)
    want_neg = min(len(neg), n - want_pos)
    want_pos = min(len(pos), n - want_neg)          # top up from the other stratum if short
    sample = ([dict(p, stratum="verifier_supported") for p in rng.sample(pos, want_pos)] +
              [dict(p, stratum="verifier_not_supported") for p in rng.sample(neg, want_neg)])
    rng.shuffle(sample)
    for i, p in enumerate(sample, 1):
        p["pair_id"] = f"P{i:03d}"

    n_overlap = min(n_overlap, len(sample))
    overlap, rest = sample[:n_overlap], sample[n_overlap:]
    sheets: dict[str, list[dict]] = {a: list(overlap) for a in annotators}
    for i, p in enumerate(rest):
        sheets[annotators[i % len(annotators)]].append(p)
    for p in overlap:
        p["in_overlap"], p["assigned_to"] = True, "+".join(annotators)
    for a in annotators:
        for p in sheets[a]:
            if not p.get("in_overlap"):
                p["in_overlap"], p["assigned_to"] = False, a

    for a in annotators:
        rows = [dict(p, label="", notes="") for p in sheets[a]]
        rng.shuffle(rows)
        _write_csv(out / f"annotator_{a}.csv", SHEET_COLUMNS, rows)
    _write_csv(out / "audit_key.csv", KEY_COLUMNS, sample)
    population = {"n_pairs_total": len(pairs), "n_verifier_supported": len(pos),
                  "share_verifier_supported": len(pos) / len(pairs),
                  "n_sampled": len(sample), "n_overlap": n_overlap, "seed": seed,
                  "annotators": list(annotators)}
    (out / "audit_population.json").write_text(json.dumps(population, indent=2), encoding="utf-8")
    (out / "AUDIT_GUIDELINES.md").write_text(GUIDELINES.format(n_overlap=n_overlap), encoding="utf-8")
    return population


_ORDER = {"supported": 2, "partial": 1, "not": 0}


def _load_audit(audit: Path) -> tuple[dict, dict, dict]:
    """Returns (key rows by pair_id, {annotator: {pair_id: label}}, population)."""
    key = {r["pair_id"]: r for r in _read_csv(audit / "audit_key.csv")}
    population = json.loads((audit / "audit_population.json").read_text(encoding="utf-8"))
    sheets = {}
    for path in sorted(audit.glob("annotator_*.csv")):
        name = path.stem.split("_", 1)[1]
        sheets[name] = {r["pair_id"]: normalize_label(r.get("label")) for r in _read_csv(path)}
    if not sheets:
        raise FileNotFoundError(f"No annotator_*.csv files in {audit}")
    return key, sheets, population


def _merge_labels(key: dict, sheets: dict) -> dict[str, str]:
    """One human label per pair; on the overlap the more conservative label wins."""
    merged: dict[str, str] = {}
    for pid in key:
        labels = [s[pid] for s in sheets.values() if pid in s and s[pid]]
        if labels:
            merged[pid] = min(labels, key=lambda lab: _ORDER[lab])
    return merged


def rescore_audit(audit_dir: str | Path, results: list[dict], verifier) -> dict:
    """Score the audited pairs with ANOTHER verifier (experiment E1: verifier bake-off).
    Uses the same human labels, so verifiers are compared on identical data."""
    from ..schemas import Hit
    from .stats import binary_report
    audit = Path(audit_dir)
    key, sheets, _ = _load_audit(audit)
    merged = _merge_labels(key, sheets)
    by_q = {str(r.get("qid")): r for r in results}
    items, gold_strict, gold_lenient = [], [], []
    for pid, lab in merged.items():
        k = key[pid]
        r = by_q.get(str(k["qid"]))
        if r is None:
            continue
        sent = next((s for s in r["sentences"] if str(s.get("index")) == str(k["sentence_index"])), None)
        ev = next((e for e in r.get("evidence") or [] if e["pmid"] == k["pmid"]), None)
        if sent is None or ev is None:
            continue
        items.append((sent["text"], verifier.candidates(Hit.from_dict(ev))))
        gold_strict.append(lab == "supported")
        gold_lenient.append(lab in ("supported", "partial"))
    scored = verifier.score_max(items)
    scores = [s[0] for s in scored]
    pred = [s >= verifier.cfg.threshold for s in scores]
    return {"scorer": verifier.scorer.name, "threshold": verifier.cfg.threshold,
            "n_pairs": len(items),
            "strict": {**binary_report(pred, gold_strict), "roc_auc": roc_auc(scores, gold_strict),
                       "threshold_sweep": sweep(scores, gold_strict)},
            "lenient": {**binary_report(pred, gold_lenient), "roc_auc": roc_auc(scores, gold_lenient)}}


def score_audit(audit_dir: str | Path, strict: bool = True, n_boot: int = 1000,
                seed: int = 0) -> dict:
    """strict=True: only 'supported' counts as supported (partial counts as not).
    The lenient variant (partial counts as supported) is reported alongside."""
    audit = Path(audit_dir)
    key, sheets, population = _load_audit(audit)
    names = list(sheets)

    report: dict = {"annotators": names, "n_pairs": len(key)}
    missing = {a: sum(1 for v in sheets[a].values() if v is None) for a in names}
    report["unlabeled_rows"] = missing

    # Agreement on the overlap.
    if len(names) >= 2:
        a, b = names[0], names[1]
        shared = [pid for pid in key if pid in sheets[a] and pid in sheets[b]
                  and sheets[a][pid] and sheets[b][pid]]
        la = [sheets[a][p] for p in shared]
        lb = [sheets[b][p] for p in shared]
        report["agreement"] = {
            "n_overlap_labeled": len(shared),
            "raw_agreement": sum(x == y for x, y in zip(la, lb)) / len(shared) if shared else None,
            "kappa_3class": cohen_kappa(la, lb),
            "kappa_binary_strict": cohen_kappa([x == "supported" for x in la],
                                               [y == "supported" for y in lb]),
            "disagreements": [{"pair_id": p, a: sheets[a][p], b: sheets[b][p]}
                              for p, x, y in zip(shared, la, lb) if x != y],
        }

    # One human label per pair (overlap: conservative merge).
    merged = _merge_labels(key, sheets)
    report["n_labeled"] = len(merged)
    report["human_label_counts"] = {lab: sum(v == lab for v in merged.values()) for lab in LABELS}

    def evaluate(lenient: bool) -> dict:
        rows = []
        for pid, lab in merged.items():
            k = key[pid]
            human = lab == "supported" or (lenient and lab == "partial")
            rows.append((k["verifier_label"] == "entailed", human,
                         float(k["verifier_entailment"]), k["stratum"]))
        pred = [r[0] for r in rows]
        gold = [r[1] for r in rows]
        res = binary_report(pred, gold)
        res["roc_auc"] = roc_auc([r[2] for r in rows], gold)

        def prec(sample):
            tp = sum(p and g for p, g, _, _ in sample)
            fp = sum(p and not g for p, g, _, _ in sample)
            return tp / (tp + fp) if tp + fp else None

        def rec(sample):
            tp = sum(p and g for p, g, _, _ in sample)
            fn = sum((not p) and g for p, g, _, _ in sample)
            return tp / (tp + fn) if tp + fn else None
        res["precision_ci95"] = bootstrap_ci(rows, prec, n_boot=n_boot, seed=seed)
        res["recall_ci95"] = bootstrap_ci(rows, rec, n_boot=n_boot, seed=seed)

        # Corrected share of truly supported citations in the whole run (stratified estimate):
        #   P(human S) = pi * P(S | verifier S) + (1 - pi) * P(S | verifier not S)
        pi = population["share_verifier_supported"]
        s_given_v = [g for p, g, _, _ in rows if p]
        s_given_not = [g for p, g, _, _ in rows if not p]
        if s_given_v and s_given_not:
            res["corrected_supported_share"] = (pi * sum(s_given_v) / len(s_given_v) +
                                                (1 - pi) * sum(s_given_not) / len(s_given_not))
        res["verifier_supported_share"] = pi
        res["threshold_sweep"] = sweep([r[2] for r in rows], gold)
        return res

    report["strict"] = evaluate(lenient=False)
    report["lenient"] = evaluate(lenient=True)
    report["primary"] = "strict" if strict else "lenient"
    return report


def audit_to_markdown(report: dict) -> str:
    def f(v, pct=False):
        if v is None:
            return "-"
        return f"{100 * v:.1f}%" if pct else f"{v:.3f}"
    lines = ["### Verifier audit (human labels vs LLM-judge verifier)", ""]
    ag = report.get("agreement")
    if ag:
        lines += [f"- Overlap pairs labeled by both annotators: {ag['n_overlap_labeled']}",
                  f"- Raw agreement: {f(ag['raw_agreement'], True)}",
                  f"- Cohen's kappa (S/P/N): {f(ag['kappa_3class'])}",
                  f"- Cohen's kappa (supported vs not): {f(ag['kappa_binary_strict'])}", ""]
    lines += ["| | Strict (partial = not) | Lenient (partial = supported) |", "|---|---|---|"]
    for key, label, pct in [("precision", "Verifier precision", True), ("recall", "Verifier recall", True),
                            ("f1", "F1", False), ("accuracy", "Accuracy", True),
                            ("roc_auc", "ROC AUC (entailment score)", False),
                            ("corrected_supported_share", "Corrected share of supported citations", True),
                            ("verifier_supported_share", "Verifier's own supported share", True)]:
        s, l = report["strict"].get(key), report["lenient"].get(key)
        lines.append(f"| {label} | {f(s, pct)} | {f(l, pct)} |")
    ci_p = report["strict"].get("precision_ci95")
    ci_r = report["strict"].get("recall_ci95")
    if ci_p or ci_r:
        lines.append("")
        if ci_p:
            lines.append(f"Strict precision 95% CI: {100 * ci_p[0]:.1f}-{100 * ci_p[1]:.1f}%")
        if ci_r:
            lines.append(f"Strict recall 95% CI: {100 * ci_r[0]:.1f}-{100 * ci_r[1]:.1f}%")
    counts = report.get("human_label_counts", {})
    lines += ["", f"Human labels: {counts}  (pairs labeled: {report.get('n_labeled')})"]
    return "\n".join(lines)
