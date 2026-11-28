"""BioASQ Task B answer metrics, computed without an LLM (reproducible).

Exact answers (scored against the expert exact_answer, synonyms allowed):
    yes/no    accuracy and macro-F1 over the yes and no classes
    factoid   strict accuracy (top candidate correct), lenient accuracy (any of the top 5),
              MRR (mean reciprocal rank of the first correct candidate)
    list      mean precision, recall and F1 of the listed items
Ideal answers (scored against the expert ideal_answer, all question types):
    ROUGE-2 and ROUGE-SU4 (recall and F1), as in the BioASQ evaluation

Matching follows BioASQ: an answer matches when it equals one of the expert's synonyms after
normalization (lowercase, punctuation and articles removed). Our generator writes prose, so the
system's exact answers are pulled out of the overview by the grader LLM; the scoring itself is
deterministic.
"""
from __future__ import annotations

import re
from collections import Counter

_PUNCT_RE = re.compile(r"[^\w\s]")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_ARTICLES = {"a", "an", "the"}


def normalize_answer(text) -> str:
    words = _PUNCT_RE.sub(" ", str(text).lower()).split()
    return " ".join(w for w in words if w not in _ARTICLES)


def expert_items(exact) -> list[list[str]]:
    """BioASQ exact answers -> list of items, each a list of normalized synonyms.
    factoid: ["syn1", "syn2"] or [["syn1", "syn2"]] -> one item; list: [["a", "a2"], ["b"]]."""
    if exact in (None, "", []):
        return []
    if isinstance(exact, str):
        exact = [exact]
    if all(isinstance(x, list) for x in exact):
        items = exact
    else:
        items = [[x for x in exact if not isinstance(x, list)]]
    return [[normalize_answer(s) for s in item if str(s).strip()] for item in items if item]


def relaxed_match(a: str, b: str) -> bool:
    """a, b normalized. Equal ignoring spaces, or whole-word containment where the shorter
    answer covers at least half of the longer one's words. Not part of the BioASQ rules: it
    forgives wording ("LAMP-2A" vs "LAMP2A", "February 2020" vs "In February 2020")."""
    if a.replace(" ", "") == b.replace(" ", ""):
        return True
    ta, tb = a.split(), b.split()
    short, long_ = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    if not short or len(short) * 2 < len(long_):
        return False
    n = len(short)
    return any(long_[i:i + n] == short for i in range(len(long_) - n + 1))


def _hit(pred: str, item: list[str], relaxed: bool) -> bool:
    return pred in item or (relaxed and any(relaxed_match(pred, s) for s in item))


# ---- exact answers ---------------------------------------------------------------------
def factoid_scores(candidates: list[str], exact, relaxed: bool = False) -> dict:
    gold = [s for item in expert_items(exact) for s in item]
    rank = next((i for i, c in enumerate(candidates[:5], 1)
                 if _hit(normalize_answer(c), gold, relaxed)), None)
    return {"strict": rank == 1, "lenient": rank is not None, "rr": 1.0 / rank if rank else 0.0}


def list_scores(items: list[str], exact, relaxed: bool = False) -> dict:
    gold = expert_items(exact)
    preds = list(dict.fromkeys(normalize_answer(x) for x in items if str(x).strip()))
    if not gold:
        return {"precision": None, "recall": None, "f1": None}
    correct_preds = sum(any(_hit(p, g, relaxed) for g in gold) for p in preds)
    found_gold = sum(any(_hit(p, g, relaxed) for p in preds) for g in gold)
    precision = correct_preds / len(preds) if preds else 0.0
    recall = found_gold / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def yesno_macro_f1(pairs: list[tuple[str | None, str]]) -> float | None:
    """pairs: (system answer, expert answer). 'unclear' / None counts as wrong for both classes."""
    if not pairs:
        return None
    f1s = []
    for cls in ("yes", "no"):
        tp = sum(s == cls and e == cls for s, e in pairs)
        fp = sum(s == cls and e != cls for s, e in pairs)
        fn = sum(s != cls and e == cls for s, e in pairs)
        if tp + fp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return sum(f1s) / len(f1s) if f1s else None


# ---- ideal answers (ROUGE) -------------------------------------------------------------
def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def _skip_bigrams(tokens: list[str], max_gap: int = 4) -> Counter:
    grams = Counter((t,) for t in tokens)          # SU = skip-bigrams plus unigrams
    for i in range(len(tokens)):
        for j in range(i + 1, min(i + max_gap + 2, len(tokens))):
            grams[(tokens[i], tokens[j])] += 1
    return grams


def _prf(sys_grams: Counter, ref_grams: Counter) -> dict:
    overlap = sum((sys_grams & ref_grams).values())
    p = overlap / sum(sys_grams.values()) if sys_grams else 0.0
    r = overlap / sum(ref_grams.values()) if ref_grams else 0.0
    return {"recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def rouge_scores(system: str, reference: str) -> dict:
    s, r = _tokens(system), _tokens(reference)
    r2 = _prf(_ngrams(s, 2), _ngrams(r, 2))
    su4 = _prf(_skip_bigrams(s), _skip_bigrams(r))
    return {"rouge2_recall": r2["recall"], "rouge2_f1": r2["f1"],
            "rougesu4_recall": su4["recall"], "rougesu4_f1": su4["f1"]}


# ---- per question and per run ----------------------------------------------------------
def question_metrics(qtype: str, system_exact, exact, system_text: str, ideal: str) -> dict:
    out: dict = {}
    qtype = (qtype or "").lower()
    if ideal:
        out.update(rouge_scores(system_text, ideal))
    if qtype == "yesno" and isinstance(exact, str):
        sys_yn = str(system_exact or "").strip().lower() or None
        out["yesno_system"] = sys_yn
        out["yesno_expert"] = exact.strip().lower()
        out["yesno_correct"] = sys_yn == out["yesno_expert"]
    elif qtype == "factoid" and exact:
        cands = system_exact if isinstance(system_exact, list) else ([system_exact] if system_exact else [])
        cands = [str(c) for c in cands]
        out.update({f"factoid_{k}": v for k, v in factoid_scores(cands, exact).items()})
        out.update({f"factoid_relaxed_{k}": v
                    for k, v in factoid_scores(cands, exact, relaxed=True).items()})
    elif qtype == "list" and exact:
        items = system_exact if isinstance(system_exact, list) else ([system_exact] if system_exact else [])
        items = [str(c) for c in items]
        out.update({f"list_{k}": v for k, v in list_scores(items, exact).items()})
        out.update({f"list_relaxed_{k}": v
                    for k, v in list_scores(items, exact, relaxed=True).items()})
    return out


def _mean(values) -> float | None:
    vals = [v for v in values if v is not None]
    return round(sum(vals) / len(vals), 4) if vals else None


def run_metrics(per_question: list[dict]) -> dict:
    yn = [m for m in per_question if "yesno_correct" in m]
    fa = [m for m in per_question if "factoid_strict" in m]
    li = [m for m in per_question if m.get("list_f1") is not None]
    ideal = [m for m in per_question if "rouge2_f1" in m]
    return {
        "yesno_n": len(yn),
        "yesno_accuracy": _mean(float(m["yesno_correct"]) for m in yn),
        "yesno_macro_f1": (round(yesno_macro_f1([(m["yesno_system"], m["yesno_expert"]) for m in yn]), 4)
                           if yn else None),
        "factoid_n": len(fa),
        "factoid_strict_acc": _mean(float(m["factoid_strict"]) for m in fa),
        "factoid_lenient_acc": _mean(float(m["factoid_lenient"]) for m in fa),
        "factoid_mrr": _mean(m["factoid_rr"] for m in fa),
        "factoid_relaxed_strict_acc": _mean(float(m["factoid_relaxed_strict"]) for m in fa),
        "factoid_relaxed_lenient_acc": _mean(float(m["factoid_relaxed_lenient"]) for m in fa),
        "factoid_relaxed_mrr": _mean(m["factoid_relaxed_rr"] for m in fa),
        "list_n": len(li),
        "list_precision": _mean(m["list_precision"] for m in li),
        "list_recall": _mean(m["list_recall"] for m in li),
        "list_f1": _mean(m["list_f1"] for m in li),
        "list_relaxed_precision": _mean(m.get("list_relaxed_precision") for m in li),
        "list_relaxed_recall": _mean(m.get("list_relaxed_recall") for m in li),
        "list_relaxed_f1": _mean(m.get("list_relaxed_f1") for m in li),
        "ideal_n": len(ideal),
        "rouge2_recall": _mean(m["rouge2_recall"] for m in ideal),
        "rouge2_f1": _mean(m["rouge2_f1"] for m in ideal),
        "rougesu4_recall": _mean(m["rougesu4_recall"] for m in ideal),
        "rougesu4_f1": _mean(m["rougesu4_f1"] for m in ideal),
    }


def run_metrics_markdown(m: dict) -> str:
    f = lambda x: "n/a" if x is None else f"{x:.3f}"  # noqa: E731
    return "\n".join([
        "### BioASQ answer metrics (deterministic)", "",
        "| Question type | n | Metric | Official (strict match) | Relaxed match |",
        "|---|---|---|---|---|",
        f"| yes/no | {m['yesno_n']} | accuracy | {f(m['yesno_accuracy'])} | - |",
        f"| yes/no | {m['yesno_n']} | macro F1 | {f(m['yesno_macro_f1'])} | - |",
        f"| factoid | {m['factoid_n']} | strict accuracy | {f(m['factoid_strict_acc'])} | {f(m.get('factoid_relaxed_strict_acc'))} |",
        f"| factoid | {m['factoid_n']} | lenient accuracy | {f(m['factoid_lenient_acc'])} | {f(m.get('factoid_relaxed_lenient_acc'))} |",
        f"| factoid | {m['factoid_n']} | MRR | {f(m['factoid_mrr'])} | {f(m.get('factoid_relaxed_mrr'))} |",
        f"| list | {m['list_n']} | mean precision | {f(m['list_precision'])} | {f(m.get('list_relaxed_precision'))} |",
        f"| list | {m['list_n']} | mean recall | {f(m['list_recall'])} | {f(m.get('list_relaxed_recall'))} |",
        f"| list | {m['list_n']} | mean F1 | {f(m['list_f1'])} | {f(m.get('list_relaxed_f1'))} |",
        f"| ideal (all) | {m['ideal_n']} | ROUGE-2 recall / F1 | {f(m['rouge2_recall'])} / {f(m['rouge2_f1'])} | - |",
        f"| ideal (all) | {m['ideal_n']} | ROUGE-SU4 recall / F1 | {f(m['rougesu4_recall'])} / {f(m['rougesu4_f1'])} | - |",
        "", "Official: a candidate must equal an expert synonym after normalization (the BioASQ "
        "rule). Relaxed: also ignores spacing and hyphens, and allows whole-word containment that "
        "covers at least half the words. The system's exact answers are extracted from the "
        "overview by the grader LLM; the scoring itself is deterministic.",
    ])
