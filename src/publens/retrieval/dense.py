"""Stage 1b: MedCPT dense retrieval, as WS2 evaluated it (isr_publens-main/medcpt.py).

MedCPT (Jin et al., Bioinformatics 2023) is a pair of BERT encoders trained contrastively on
255M PubMed search logs: the query encoder embeds questions, the article encoder embeds
(title, abstract) pairs. Both use the [CLS] vector; vectors are L2-normalised so the inner
product is cosine similarity, and search is exact (FAISS IndexFlatIP).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch

from .models import inference, load_model

DIM = 768


class MedCPTEncoder:
    def __init__(self, query_model: str, article_model: str, device: torch.device,
                 precision: str = "fp32", query_max_length: int = 64,
                 article_max_length: int = 512):
        self.query_model = query_model
        self.article_model = article_model
        self.device = device
        self.precision = precision
        self.query_max_length = query_max_length
        self.article_max_length = article_max_length

    def _embed(self, model, encoded) -> np.ndarray:
        with inference(self.device, self.precision):
            cls = model(**encoded.to(self.device)).last_hidden_state[:, 0, :]
        cls = torch.nn.functional.normalize(cls.float(), p=2, dim=1)
        return cls.cpu().numpy().astype(np.float32)

    def encode_queries(self, queries: list[str], batch_size: int = 32) -> np.ndarray:
        tokenizer, model = load_model(self.query_model, "encoder", self.device)
        out = []
        for s in range(0, len(queries), batch_size):
            enc = tokenizer(queries[s:s + batch_size], truncation=True, padding=True,
                            max_length=self.query_max_length, return_tensors="pt")
            out.append(self._embed(model, enc))
        return np.concatenate(out) if out else np.zeros((0, DIM), np.float32)

    def encode_articles(self, titles: list[str], abstracts: list[str], batch_size: int = 16,
                        checkpoint_dir: Path | None = None, progress=None) -> np.ndarray:
        """Embeds (title, abstract) pairs. Batches are formed from documents of similar length
        (less padding: ~30% faster on CPU than corpus order), and finished chunks are saved to
        `checkpoint_dir` so an interrupted build resumes where it stopped."""
        tokenizer, model = load_model(self.article_model, "encoder", self.device)
        n = len(titles)
        lengths = [len(ids) for ids in tokenizer(titles, abstracts, truncation=True,
                                                 max_length=self.article_max_length)["input_ids"]]
        order = np.argsort(np.asarray(lengths), kind="stable")[::-1]   # longest first
        vectors = np.zeros((n, DIM), dtype=np.float32)
        chunk = max(batch_size, 256)
        started, done_new = time.time(), 0
        for c, start in enumerate(range(0, n, chunk)):
            idx = order[start:start + chunk]
            saved = checkpoint_dir / f"chunk_{c:05d}.npy" if checkpoint_dir else None
            if saved is not None and saved.exists():
                vectors[idx] = np.load(saved)
                if progress:
                    progress(min(start + chunk, n), n, None)
                continue
            part = np.zeros((len(idx), DIM), dtype=np.float32)
            for b in range(0, len(idx), batch_size):
                sub = idx[b:b + batch_size]
                enc = tokenizer([titles[i] for i in sub], [abstracts[i] for i in sub],
                                truncation=True, padding=True,
                                max_length=self.article_max_length, return_tensors="pt")
                part[b:b + len(sub)] = self._embed(model, enc)
                done_new += len(sub)
                if progress:
                    rate = done_new / max(time.time() - started, 1e-6)
                    progress(start + b + len(sub), n, rate)
            vectors[idx] = part
            if saved is not None:
                saved.parent.mkdir(parents=True, exist_ok=True)
                np.save(saved, part)
        return vectors


class DenseIndex:
    def __init__(self, index: faiss.Index):
        self.index = index

    @property
    def ntotal(self) -> int:
        return self.index.ntotal

    @classmethod
    def from_vectors(cls, vectors: np.ndarray) -> "DenseIndex":
        if not np.isfinite(vectors).all():
            raise ValueError("Document embeddings contain non-finite values")
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype=np.float32))
        return cls(index)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        return cls(faiss.read_index(str(path)))

    def search(self, query_vector: np.ndarray, depth: int,
               allowed: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(document positions, cosine scores), best first. `allowed` restricts the search to
        some document positions (filters)."""
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        params = None
        if allowed is not None:
            if len(allowed) == 0:
                return np.zeros(0, np.int64), np.zeros(0, np.float32)
            params = faiss.SearchParameters()
            params.sel = faiss.IDSelectorBatch(np.asarray(allowed, dtype=np.int64))
            depth = min(depth, len(allowed))
        depth = min(depth, self.ntotal)
        scores, positions = self.index.search(q, depth, params=params)
        keep = positions[0] >= 0
        return positions[0][keep].astype(np.int64), scores[0][keep]


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
