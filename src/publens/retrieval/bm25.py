"""Stage 1a: BM25 lexical retrieval, exactly as WS2 evaluated it (isr_publens-main/bm25.py).

* bm25s, Lucene BM25 variant, k1 = 1.2, b = 0.75
* English stopwords, PyStemmer English stemmer, token pattern (?u)\\b\\w+\\b
* title and abstract are indexed separately and combined per document as
      score = max(title, text) + 0.5 * min(title, text)
  so a match in either field counts fully and a match in both earns a bonus.
"""
from __future__ import annotations

import json
from pathlib import Path

import bm25s
import numpy as np
import Stemmer

TOKEN_PATTERN = r"(?u)\b\w+\b"
FIELDS = ("title", "text")


def tokenize(texts: list[str], show_progress: bool = False) -> list[list[str]]:
    # One stemmer per call: PyStemmer objects are not thread-safe and are cheap to create.
    return bm25s.tokenize(list(texts), stopwords="english", stemmer=Stemmer.Stemmer("english"),
                          token_pattern=TOKEN_PATTERN, return_ids=False,
                          show_progress=show_progress)


def top_indices(scores: np.ndarray, depth: int) -> np.ndarray:
    """Top-`depth` document positions, highest score first: the same selection WS2's bm25.py
    uses (argpartition, then a stable sort), so candidate sets match on ties."""
    depth = min(depth, len(scores))
    if depth <= 0:
        return np.zeros(0, dtype=np.int64)
    candidates = np.argpartition(scores, -depth)[-depth:]
    return candidates[np.argsort(scores[candidates], kind="stable")[::-1]]


class BM25Index:
    def __init__(self, indexes: dict[str, bm25s.BM25], n_docs: int, tie_breaker: float = 0.5):
        self.indexes = indexes
        self.n_docs = n_docs
        self.tie_breaker = tie_breaker

    @classmethod
    def build(cls, titles: list[str], texts: list[str], k1: float = 1.2, b: float = 0.75,
              tie_breaker: float = 0.5, show_progress: bool = True) -> "BM25Index":
        indexes = {}
        for name, values in (("title", titles), ("text", texts)):
            if not any(v.strip() for v in values):      # e.g. a corpus without titles
                continue
            tokens = tokenize(values, show_progress=show_progress)
            index = bm25s.BM25(k1=k1, b=b, method="lucene")
            index.index(tokens, show_progress=show_progress)
            indexes[name] = index
        if not indexes:
            raise ValueError("Cannot build BM25: every title and text is empty")
        return cls(indexes, len(titles), tie_breaker)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for name, index in self.indexes.items():
            index.save(directory / name, show_progress=False)
        (directory / "fields.json").write_text(json.dumps(list(self.indexes)), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path, n_docs: int, tie_breaker: float = 0.5) -> "BM25Index":
        names = json.loads((directory / "fields.json").read_text(encoding="utf-8"))
        indexes = {n: bm25s.BM25.load(directory / n, mmap=False, show_progress=False)
                   for n in names}
        return cls(indexes, n_docs, tie_breaker)

    def scores(self, query: str) -> np.ndarray:
        tokens = tokenize([query])[0]
        if not tokens:                   # all stopwords ("what is the"): nothing matches
            return np.zeros(self.n_docs, dtype=np.float32)
        per_field = [index.get_scores(tokens) for index in self.indexes.values()]
        if len(per_field) == 1:
            return np.asarray(per_field[0], dtype=np.float32)
        title, text = per_field
        return (np.maximum(title, text) + self.tie_breaker * np.minimum(title, text)).astype(np.float32)

    def query_terms(self, query: str) -> list[str]:
        """Stemmed query terms that occur in the index (shown in the UI's explanation)."""
        tokens = tokenize([query])[0]
        vocab = set()
        for index in self.indexes.values():
            vocab.update(index.vocab_dict)
        return [t for t in dict.fromkeys(tokens) if t in vocab]
