"""Ranking metrics, matching ranx's defaults (what WS2's pipeline.py reported):

* relevant  = qrels grade >= 1
* nDCG@k    = DCG@k / IDCG@k with linear gain (Järvelin & Kekäläinen): sum grade_i / log2(i + 1)
* MRR@k     = 1 / rank of the first relevant document in the top k (0 if none)
* Recall@k  = relevant documents in the top k / all relevant documents
* P@k       = relevant documents in the top k / k
"""
from __future__ import annotations

import math
from collections.abc import Sequence


def _relevant(qrels: dict[str, int]) -> dict[str, int]:
    return {d: int(g) for d, g in qrels.items() if int(g) >= 1}


def ndcg(ranked: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    rel = _relevant(qrels)
    if not rel:
        return 0.0
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def mrr(ranked: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    rel = _relevant(qrels)
    for i, d in enumerate(ranked[:k]):
        if d in rel:
            return 1.0 / (i + 1)
    return 0.0


def recall(ranked: Sequence[str], qrels: dict[str, int], k: int = 100) -> float:
    rel = _relevant(qrels)
    if not rel:
        return 0.0
    return sum(1 for d in ranked[:k] if d in rel) / len(rel)


def precision(ranked: Sequence[str], qrels: dict[str, int], k: int = 10) -> float:
    rel = _relevant(qrels)
    return sum(1 for d in ranked[:k] if d in rel) / k if k else 0.0


def found(ranked: Sequence[str], qrels: dict[str, int], k: int = 10) -> int:
    rel = _relevant(qrels)
    return sum(1 for d in ranked[:k] if d in rel)


def first_relevant_rank(ranked: Sequence[str], qrels: dict[str, int]) -> int | None:
    rel = _relevant(qrels)
    for i, d in enumerate(ranked):
        if d in rel:
            return i + 1
    return None


def query_scorecard(ranked: Sequence[str], qrels: dict[str, int]) -> dict:
    """The per-question numbers shown in the UI."""
    return {"ndcg@10": round(ndcg(ranked, qrels, 10), 4), "mrr@10": round(mrr(ranked, qrels, 10), 4),
            "p@10": round(precision(ranked, qrels, 10), 4),
            "recall@100": round(recall(ranked, qrels, 100), 4),
            "found@10": found(ranked, qrels, 10), "first_relevant": first_relevant_rank(ranked, qrels)}


METRICS = {"nDCG@10": lambda r, q: ndcg(r, q, 10), "MRR@10": lambda r, q: mrr(r, q, 10),
           "Recall@100": lambda r, q: recall(r, q, 100), "P@10": lambda r, q: precision(r, q, 10),
           "Recall@10": lambda r, q: recall(r, q, 10)}


def evaluate_run(run: dict[str, Sequence[str]], qrels: dict[str, dict[str, int]]) -> dict:
    """Mean of each metric over the queries that have at least one relevant document."""
    qids = [q for q in qrels if _relevant(qrels[q])]
    out = {}
    for name, fn in METRICS.items():
        vals = [fn(run.get(q, []), qrels[q]) for q in qids]
        out[name] = sum(vals) / len(vals) if vals else 0.0
    out["queries"] = len(qids)
    return out
