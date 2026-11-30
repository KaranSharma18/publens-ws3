"""Stage 2: reciprocal rank fusion (Cormack et al., SIGIR 2009), as in WS2's rrf.py.

    RRF(d) = sum over rankings r of 1 / (k + rank_r(d))        k = 60, ranks start at 1

A document found by only one retriever stays a candidate. Ties are broken by document id, so
the fused order is deterministic. RRF uses ranks only, so it needs no score calibration between
BM25 (unbounded) and MedCPT (cosine).
"""
from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60,
                           top_k: int | None = None) -> list[tuple[str, float]]:
    if k < 1:
        raise ValueError("RRF k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return fused[:top_k] if top_k else fused
