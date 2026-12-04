"""The PubLens search engine: WS2's best-performing pipeline behind one call.

    question ─┬─► BM25 (bm25s)          top 1000 ─┐
              └─► MedCPT dense (FAISS)  top 1000 ─┴─► RRF (k=60) ─► top N ─► MedCPT cross-encoder
                                                                              (re-scores N, N=20 live)

Every hit carries its provenance: its rank and score in each stage, so the UI can explain why it
is where it is. Other modes run a prefix of the pipeline, for side-by-side comparisons.
"""
from __future__ import annotations

import threading
import time
from collections import OrderedDict

import numpy as np

from .. import metrics
from ..corpus import Corpus
from ..settings import Settings
from .bm25 import top_indices
from .dense import MedCPTEncoder
from .fusion import reciprocal_rank_fusion
from .index import load_indexes
from .models import configure_threads, load_model, resolve_device
from .rerank import CrossEncoderReranker

MODES = {
    "publens": {"stages": ["bm25", "medcpt", "rrf", "rerank"],
                "label": "PubLens (BM25 + MedCPT → RRF → cross-encoder)"},
    "hybrid": {"stages": ["bm25", "medcpt", "rrf"], "label": "Hybrid (BM25 + MedCPT → RRF)"},
    "medcpt": {"stages": ["medcpt"], "label": "MedCPT dense only"},
    "bm25": {"stages": ["bm25"], "label": "BM25 only"},
}
STAGE_INFO = {
    "bm25": ("BM25", "Lexical match on title + abstract (bm25s, Lucene, k1=1.2, b=0.75)"),
    "medcpt": ("MedCPT", "Dense semantic match (MedCPT query/article encoders, FAISS)"),
    "rrf": ("RRF", "Reciprocal rank fusion of both lists (k=60)"),
    "rerank": ("Cross-encoder", "MedCPT cross-encoder reads question + abstract together"),
}
SCORE_KIND = {"bm25": "BM25 score", "medcpt": "cosine similarity", "rrf": "RRF score",
              "rerank": "cross-encoder logit"}
DOC_FIELDS = ("year", "journal", "journal_abbrev", "authors", "doi", "publication_types",
              "sections", "url", "origin")


class SearchEngine:
    def __init__(self, corpus: Corpus, settings: Settings):
        self.corpus = corpus
        self.settings = settings
        r = settings.retrieval
        self.threads = configure_threads(r.threads)
        self.device = resolve_device(r.device)
        self.encoder = MedCPTEncoder(r.query_model, r.article_model, self.device, r.precision,
                                     r.query_max_length, r.article_max_length)
        self.reranker = CrossEncoderReranker(r.cross_model, self.device, r.precision,
                                             r.cross_max_length, r.rerank_batch_size,
                                             cache_path=settings.cache_dir / "rerank_scores.sqlite",
                                             use_cache=settings.app.use_cache)
        self.doc_ids = [d["doc_id"] for d in corpus.docs]
        self.years = np.array([d["year"] if isinstance(d.get("year"), int) else -1
                               for d in corpus.docs])
        self.bm25 = None
        self.dense = None
        self.models_ready = False
        self._lock = threading.Lock()
        self._qvec: OrderedDict[str, np.ndarray] = OrderedDict()

    # -- lifecycle ------------------------------------------------------------------------
    def load(self) -> "SearchEngine":
        self.bm25, self.dense = load_indexes(self.corpus, self.settings)
        return self

    def warm_up(self) -> None:
        """Load both query-time models so the first real search is not slow."""
        self.encoder.encode_queries(["warm up"])
        load_model(self.settings.retrieval.cross_model, "cross", self.device)
        self.models_ready = True

    # -- stages (also used by `publens eval`) ---------------------------------------------
    def allowed(self, year_min: int | None = None, year_max: int | None = None) -> np.ndarray | None:
        if year_min is None and year_max is None:
            return None
        lo = year_min if year_min is not None else -10**9
        hi = year_max if year_max is not None else 10**9
        return np.flatnonzero((self.years >= lo) & (self.years <= hi) & (self.years > 0))

    def query_vector(self, query: str) -> np.ndarray:
        if not self.settings.app.use_cache:
            return self.encoder.encode_queries([query])[0]
        if query not in self._qvec:
            self._qvec[query] = self.encoder.encode_queries([query])[0]
            if len(self._qvec) > 2000:
                self._qvec.popitem(last=False)
        return self._qvec[query]

    def _sorted(self, positions, scores) -> list[tuple[str, float]]:
        # Same order WS2 fed into RRF: by score, ties by document id (run_utils.write_run).
        rows = [(self.doc_ids[int(i)], float(s)) for i, s in zip(positions, scores)]
        rows.sort(key=lambda row: (-row[1], row[0]))
        return rows

    def bm25_ranking(self, query: str, depth: int, allowed=None) -> list[tuple[str, float]]:
        scores = self.bm25.scores(query)
        if allowed is not None:
            masked = np.full_like(scores, -np.inf)
            masked[allowed] = scores[allowed]
            scores = masked
        idx = top_indices(scores, depth)
        if allowed is not None:
            idx = idx[np.isfinite(scores[idx])]
        return self._sorted(idx, scores[idx])

    def dense_ranking(self, query: str, depth: int, allowed=None,
                      vector: np.ndarray | None = None) -> list[tuple[str, float]]:
        vec = self.query_vector(query) if vector is None else vector
        positions, scores = self.dense.search(vec, depth, allowed)
        return self._sorted(positions, scores)

    def rerank(self, query: str, doc_ids: list[str]) -> tuple[list[tuple[str, float]], int]:
        return self.reranker.rerank(query, [self.corpus.doc(d) for d in doc_ids])

    # -- the search call ------------------------------------------------------------------
    def search(self, query: str, mode: str = "publens", k: int | None = None,
               rerank_depth: int | None = None, first_stage_depth: int | None = None,
               rrf_k: int | None = None, year_min: int | None = None,
               year_max: int | None = None, qid: str | None = None) -> dict:
        query = " ".join((query or "").split())
        if not query:
            raise ValueError("Empty query")
        if mode not in MODES:
            raise ValueError(f"Unknown mode '{mode}' (use {', '.join(MODES)})")
        r = self.settings.retrieval
        k = max(1, k or r.results)
        depth = max(1, first_stage_depth or r.first_stage_depth)
        rrf_k = rrf_k or r.rrf_k
        rerank_depth = r.rerank_depth if rerank_depth is None else max(0, rerank_depth)
        stages = MODES[mode]["stages"]
        allowed = self.allowed(year_min, year_max)
        lists: dict[str, list[tuple[str, float]]] = {}
        timing: list[dict] = []
        started = time.perf_counter()

        def clock(name, t0, n, **extra):
            timing.append({"stage": name, "label": STAGE_INFO[name][0],
                           "detail": STAGE_INFO[name][1],
                           "ms": round((time.perf_counter() - t0) * 1000, 1),
                           "candidates": n, **extra})

        with self._lock:     # one search at a time: the models share the CPU anyway
            if "bm25" in stages:
                t0 = time.perf_counter()
                lists["bm25"] = self.bm25_ranking(query, depth, allowed)
                matched = sum(1 for _, s in lists["bm25"] if s > 0)
                clock("bm25", t0, len(lists["bm25"]), matched=matched)
            if "medcpt" in stages:
                t0 = time.perf_counter()
                lists["medcpt"] = self.dense_ranking(query, depth, allowed)
                clock("medcpt", t0, len(lists["medcpt"]))
            if "rrf" in stages:
                t0 = time.perf_counter()
                lists["rrf"] = reciprocal_rank_fusion(
                    [[d for d, _ in lists["bm25"]], [d for d, _ in lists["medcpt"]]], rrf_k)
                clock("rrf", t0, len(lists["rrf"]))
            final = lists[[s for s in stages if s != "rerank"][-1]]
            if "rerank" in stages and rerank_depth > 0:
                t0 = time.perf_counter()
                head = [d for d, _ in lists["rrf"][:rerank_depth]]
                ranked, n_cached = self.rerank(query, head)
                lists["rerank"] = ranked
                final = ranked + lists["rrf"][rerank_depth:]     # the tail keeps fused order
                clock("rerank", t0, len(head), cached=n_cached)

        position = {name: {d: (i + 1, s) for i, (d, s) in enumerate(rows)}
                    for name, rows in lists.items()}
        n_reranked = len(lists.get("rerank", []))
        if qid is None:
            qid = self.corpus.find_query(query)
        qrels = self.corpus.qrels.get(qid, {}) if qid else {}
        hits = []
        for i, (doc_id, score) in enumerate(final[:k]):
            doc = self.corpus.doc(doc_id)
            stage = "rerank" if i < n_reranked else ("rrf" if "rrf" in lists else stages[0])
            hit = {"rank": i + 1, "doc_id": doc_id,
                   "pmid": doc_id if doc_id.isdigit() else None,
                   "title": doc.get("title", ""), "abstract": doc.get("text", ""),
                   "score": round(score, 6), "score_kind": SCORE_KIND[stage],
                   "reranked": i < n_reranked,
                   "ranks": {n: position[n].get(doc_id, (None, None))[0] for n in lists},
                   "scores": {n: (None if position[n].get(doc_id) is None
                                  else round(position[n][doc_id][1], 6)) for n in lists}}
            for f in DOC_FIELDS:
                if doc.get(f) not in (None, "", []):
                    hit[f] = doc[f]
            if qrels:
                hit["gold"] = qrels.get(doc_id, 0)
            hits.append(hit)

        stage_top = {}
        for name, rows in lists.items():
            stage_top[name] = []
            for doc_id, score in rows[:10]:
                doc = self.corpus.doc(doc_id)
                stage_top[name].append({"doc_id": doc_id, "title": doc.get("title", ""),
                                        "year": doc.get("year"), "score": round(score, 6),
                                        "gold": qrels.get(doc_id, 0) if qrels else None})

        benchmark = None
        if qid and qrels:
            final_ids = [d for d, _ in final]
            per_stage = {n: metrics.query_scorecard([d for d, _ in rows], qrels)
                         for n, rows in lists.items() if n != "rerank"}
            per_stage["final"] = metrics.query_scorecard(final_ids, qrels)
            extras = self.corpus.questions.get(qid, {})
            benchmark = {"qid": qid, "relevant": sum(1 for g in qrels.values() if g > 0),
                         "scorecards": per_stage, "type": extras.get("type"),
                         "ideal_answer": extras.get("ideal_answer"),
                         "exact_answer": extras.get("exact_answer")}
        return {
            "query": query, "mode": mode, "mode_label": MODES[mode]["label"],
            "corpus": self.corpus.name, "documents": len(self.corpus),
            "params": {"k": k, "first_stage_depth": depth, "rrf_k": rrf_k,
                       "rerank_depth": rerank_depth if "rerank" in stages else 0,
                       "year_min": year_min, "year_max": year_max,
                       "filtered_documents": None if allowed is None else int(len(allowed))},
            "stages": timing, "total_ms": round((time.perf_counter() - started) * 1000, 1),
            "query_terms": self.bm25.query_terms(query) if self.bm25 else [],
            "hits": hits, "stage_top": stage_top, "benchmark": benchmark,
        }
