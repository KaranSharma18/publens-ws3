"""Build, check and load the on-disk indexes of a corpus.

    indexes/<corpus folder>/
        docids.json             row -> doc_id (shared by both indexes)
        bm25/                   bm25s title + text indexes, manifest.json
        dense/medcpt.faiss      MedCPT article embeddings (FAISS IndexFlatIP), manifest.json
        dense/partial/...       checkpoint chunks while an encoding run is in progress

Each index has a manifest with the corpus fingerprint and every parameter that changes it. An
index is reused only when its manifest matches, so replacing the corpus files (or changing a
model or BM25 parameter) triggers a rebuild of just the parts that are stale.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

from ..corpus import Corpus
from ..settings import Settings
from .bm25 import BM25Index
from .dense import DenseIndex, MedCPTEncoder
from .models import configure_threads, resolve_device

INDEX_VERSION = 1


def bm25_manifest(corpus: Corpus, settings: Settings) -> dict:
    r = settings.retrieval
    return {"version": INDEX_VERSION, "corpus_fingerprint": corpus.fingerprint,
            "documents": len(corpus), "method": "lucene", "k1": r.bm25_k1, "b": r.bm25_b,
            "fields": ["title", "text"], "analyzer": "english stopwords + PyStemmer english"}


def dense_manifest(corpus: Corpus, settings: Settings) -> dict:
    r = settings.retrieval
    return {"version": INDEX_VERSION, "corpus_fingerprint": corpus.fingerprint,
            "documents": len(corpus), "article_model": r.article_model,
            "max_length": r.article_max_length, "normalized": True, "faiss": "IndexFlatIP"}


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _matches(saved: dict | None, expected: dict) -> bool:
    return bool(saved) and all(saved.get(k) == v for k, v in expected.items())


def index_status(corpus: Corpus, settings: Settings) -> dict:
    root = settings.index_dir
    bm25_ok = _matches(_read(root / "bm25" / "manifest.json"), bm25_manifest(corpus, settings))
    dense_saved = _read(root / "dense" / "manifest.json")
    dense_ok = (_matches(dense_saved, dense_manifest(corpus, settings))
                and (root / "dense" / "medcpt.faiss").exists())
    ids_ok = _read(root / "docids.json") == [d["doc_id"] for d in corpus.docs] if (
        root / "docids.json").exists() else False
    return {"dir": str(root), "bm25": bm25_ok and ids_ok, "dense": dense_ok and ids_ok,
            "ready": bm25_ok and dense_ok and ids_ok,
            "dense_built": (dense_saved or {}).get("built"),
            "dense_seconds": (dense_saved or {}).get("seconds")}


def _progress_printer(label: str, log=print, every_s: float = 5.0):
    state = {"last": 0.0}

    def report(done: int, total: int, rate: float | None):
        now = time.time()
        if now - state["last"] < every_s and done < total:
            return
        state["last"] = now
        eta = f", ~{(total - done) / rate / 60:.1f} min left" if rate else ""
        speed = f" ({rate:.1f} docs/s{eta})" if rate else " (resumed from checkpoint)"
        log(f"  {label}: {done}/{total} documents{speed}")
        sys.stdout.flush()
    return report


def build_index(corpus: Corpus, settings: Settings, rebuild: bool = False, log=print) -> dict:
    root = settings.index_dir
    root.mkdir(parents=True, exist_ok=True)
    r = settings.retrieval
    status = index_status(corpus, settings)          # stale if the doc list or params changed
    need_bm25 = rebuild or not status["bm25"]
    need_dense = rebuild or not status["dense"]
    (root / "docids.json").write_text(json.dumps([d["doc_id"] for d in corpus.docs]),
                                      encoding="utf-8")
    titles = [d["title"] for d in corpus.docs]
    texts = [d["text"] for d in corpus.docs]

    if need_bm25:
        t = time.time()
        log(f"[index] BM25 over {len(corpus)} documents (title + abstract fields)...")
        index = BM25Index.build(titles, texts, r.bm25_k1, r.bm25_b, r.tie_breaker,
                                show_progress=False)
        shutil.rmtree(root / "bm25", ignore_errors=True)
        index.save(root / "bm25")
        manifest = {**bm25_manifest(corpus, settings), "built": time.strftime("%Y-%m-%d %H:%M"),
                    "seconds": round(time.time() - t, 1)}
        (root / "bm25" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log(f"[index] BM25 done in {time.time() - t:.1f}s")
    else:
        log("[index] BM25 index is up to date")

    if need_dense:
        configure_threads(r.threads)
        device = resolve_device(r.device)
        encoder = MedCPTEncoder(r.query_model, r.article_model, device, r.precision,
                                r.query_max_length, r.article_max_length)
        partial = root / "dense" / "partial" / corpus.fingerprint
        if rebuild:
            shutil.rmtree(root / "dense", ignore_errors=True)
        log(f"[index] MedCPT article embeddings for {len(corpus)} documents on {device} "
            f"({r.precision}, batch {r.encode_batch_size}). This is the slow, one-time step: "
            f"roughly {len(corpus) / 5 / 60:.0f}-{len(corpus) / 3 / 60:.0f} min on a laptop CPU. "
            "It resumes if interrupted.")
        t = time.time()
        vectors = encoder.encode_articles(titles, texts, r.encode_batch_size, partial,
                                          _progress_printer("MedCPT embeddings", log))
        dense = DenseIndex.from_vectors(vectors)
        dense.save(root / "dense" / "medcpt.faiss")
        manifest = {**dense_manifest(corpus, settings), "precision": r.precision,
                    "device": str(device), "built": time.strftime("%Y-%m-%d %H:%M"),
                    "seconds": round(time.time() - t, 1)}
        (root / "dense" / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        shutil.rmtree(root / "dense" / "partial", ignore_errors=True)
        log(f"[index] MedCPT done in {(time.time() - t) / 60:.1f} min")
    else:
        log("[index] MedCPT index is up to date")
    return index_status(corpus, settings)


def load_indexes(corpus: Corpus, settings: Settings) -> tuple[BM25Index, DenseIndex]:
    root = settings.index_dir
    status = index_status(corpus, settings)
    if not status["ready"]:
        raise RuntimeError(f"Indexes for {corpus.name} are missing or stale. "
                           f"Run: uv run publens index --corpus {corpus.path}")
    bm25 = BM25Index.load(root / "bm25", len(corpus), settings.retrieval.tie_breaker)
    dense = DenseIndex.load(root / "dense" / "medcpt.faiss")
    if dense.ntotal != len(corpus):
        raise RuntimeError("Dense index size does not match the corpus; rebuild with --rebuild")
    return bm25, dense
