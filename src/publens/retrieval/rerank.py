"""Stage 3: MedCPT cross-encoder reranking, as in WS2's cross_encoder.py.

The cross-encoder reads the question and one article together ("[CLS] query [SEP] title
abstract [SEP]", up to 512 tokens) and outputs a relevance logit. It is far more accurate than
the first-stage retrievers because every query word can attend to every article word, but it
costs one BERT pass per candidate, so it only re-scores the top fused candidates.

With [app] use_cache = true, scores are cached in memory and on disk (sqlite), keyed by model,
query and document, so a repeated question is re-ranked instantly even after a restart. With
use_cache = false (the default) every question is re-scored live.
"""
from __future__ import annotations

import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from .models import inference, load_model


def passage(doc: dict) -> str:
    """The text the cross-encoder reads: title and abstract, as WS2 built it."""
    return f"{doc.get('title', '')} {doc.get('text', '')}".strip()


class ScoreCache:
    def __init__(self, path: Path | None, max_memory: int = 50_000, enabled: bool = True):
        self.memory: OrderedDict[tuple, float] = OrderedDict()
        self.max_memory = max_memory if enabled else 0      # disabled: nothing is kept
        self.lock = threading.Lock()
        self.db = None
        if path is not None and enabled:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(path), check_same_thread=False)
            self.db.execute("CREATE TABLE IF NOT EXISTS scores "
                            "(model TEXT, query TEXT, doc_id TEXT, score REAL, "
                            "PRIMARY KEY (model, query, doc_id))")
            self.db.commit()

    def get_many(self, model: str, query: str, doc_ids: list[str]) -> dict[str, float]:
        found = {}
        with self.lock:
            for d in doc_ids:
                key = (model, query, d)
                if key in self.memory:
                    self.memory.move_to_end(key)
                    found[d] = self.memory[key]
            missing = [d for d in doc_ids if d not in found]
            if self.db is not None and missing:
                for i in range(0, len(missing), 500):
                    part = missing[i:i + 500]
                    marks = ",".join("?" * len(part))
                    rows = self.db.execute(
                        f"SELECT doc_id, score FROM scores WHERE model=? AND query=? "
                        f"AND doc_id IN ({marks})", [model, query, *part]).fetchall()
                    for d, s in rows:
                        found[d] = s
                        self.memory[(model, query, d)] = s
        return found

    def put_many(self, model: str, query: str, scores: dict[str, float]) -> None:
        with self.lock:
            for d, s in scores.items():
                self.memory[(model, query, d)] = s
            while len(self.memory) > self.max_memory:
                self.memory.popitem(last=False)
            if self.db is not None:
                self.db.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?)",
                                    [(model, query, d, s) for d, s in scores.items()])
                self.db.commit()


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: torch.device, precision: str = "fp32",
                 max_length: int = 512, batch_size: int = 16, cache_path: Path | None = None,
                 use_cache: bool = True):
        self.model_name = model_name
        self.device = device
        self.precision = precision
        self.max_length = max_length
        self.batch_size = batch_size
        self.cache = ScoreCache(cache_path, enabled=use_cache)
        self.cache_key = f"{model_name}|{max_length}|{precision}"

    def _score_pairs(self, query: str, passages: list[str]) -> list[float]:
        tokenizer, model = load_model(self.model_name, "cross", self.device)
        if not passages:
            return []
        lengths = [len(p) for p in passages]
        order = np.argsort(lengths, kind="stable")[::-1]     # similar lengths share a batch
        scores = np.zeros(len(passages), dtype=np.float64)
        for s in range(0, len(order), self.batch_size):
            idx = order[s:s + self.batch_size]
            enc = tokenizer([query] * len(idx), [passages[i] for i in idx], truncation=True,
                            padding=True, max_length=self.max_length,
                            return_tensors="pt").to(self.device)
            with inference(self.device, self.precision):
                logits = model(**enc).logits
            if logits.ndim != 2 or logits.shape[1] not in (1, 2):
                raise ValueError("MedCPT cross-encoder must return one or two logits")
            rel = logits[:, 0] if logits.shape[1] == 1 else logits[:, 1]
            scores[idx] = rel.float().cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("Cross-encoder produced non-finite scores")
        return scores.tolist()

    def score(self, query: str, docs: list[dict]) -> tuple[dict[str, float], int]:
        """{doc_id: relevance logit} for the given documents, and how many came from cache."""
        ids = [d["doc_id"] for d in docs]
        cached = self.cache.get_many(self.cache_key, query, ids)
        todo = [d for d in docs if d["doc_id"] not in cached]
        fresh = dict(zip([d["doc_id"] for d in todo],
                         self._score_pairs(query, [passage(d) for d in todo])))
        if fresh:
            self.cache.put_many(self.cache_key, query, fresh)
        return {**cached, **fresh}, len(cached)

    def rerank(self, query: str, docs: list[dict]) -> tuple[list[tuple[str, float]], int]:
        """Documents sorted by cross-encoder score (ties by id), and the cache-hit count."""
        scores, n_cached = self.score(query, docs)
        ranked = sorted(((d["doc_id"], scores[d["doc_id"]]) for d in docs),
                        key=lambda item: (-item[1], item[0]))
        return ranked, n_cached
