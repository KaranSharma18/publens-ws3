"""Where WS3 gets its evidence (the 'hits') for each question.

    gold     BioASQ gold articles, fetched by PMID      -> "perfect retrieval" upper bound
    pubmed   PubMed Best Match on a keyword form        -> stand-in while search() is not ready
    trec     WS2's TREC run file + WS1's corpus.jsonl   -> the real pipeline, offline
    search   WS2's search() function, imported live     -> the real pipeline, live
    file     a hits JSON written earlier by `ws3 build-hits`

All providers return list[Hit] in rank order. `build_hits` writes
{qid: {"question": ..., "hits": [...]}} so runs are reproducible.
"""
from __future__ import annotations

import importlib
import inspect
import json
from collections import defaultdict
from pathlib import Path

from ..schemas import Hit
from ..text_utils import question_to_keywords
from .bioasq import QuestionRecord


class GoldHits:
    def __init__(self, store, k: int = 8):
        self.store, self.k = store, k

    def __call__(self, rec: QuestionRecord) -> list[Hit]:
        return self.store.get_hits(rec.gold_pmids)[: self.k]


class PubMedKeywordHits:
    def __init__(self, store, k: int = 8, retmax: int = 20):
        self.store, self.k, self.retmax = store, k, retmax

    def __call__(self, rec: QuestionRecord) -> list[Hit]:
        term = rec.keywords or question_to_keywords(rec.question)
        pmids = self.store.esearch(term, retmax=self.retmax, maxdate=rec.cutoff_year)
        return self.store.get_hits(pmids)[: self.k]


class TrecRunHits:
    """Top-k from a TREC run file ('qid Q0 docid rank score tag'), text from corpus.jsonl."""

    def __init__(self, run_path: str | Path, corpus_path: str | Path, k: int = 8):
        self.k = k
        ranked: dict[str, list[tuple[float, int, str]]] = defaultdict(list)
        with open(run_path, encoding="utf-8") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 6:
                    continue
                qid, _, docid, rank, score = parts[:5]
                ranked[qid].append((-float(score), int(rank), docid))
        self.top = {q: [d for _, _, d in sorted(v)][:k] for q, v in ranked.items()}
        needed = {d for docs in self.top.values() for d in docs}
        self.docs: dict[str, dict] = {}
        with open(corpus_path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                pmid = str(rec.get("pmid") or rec.get("id") or rec.get("_id"))
                if pmid in needed:
                    self.docs[pmid] = rec

    def __call__(self, rec: QuestionRecord) -> list[Hit]:
        hits = []
        for rank, pmid in enumerate(self.top.get(str(rec.id), []), 1):
            if pmid in self.docs:
                hit = Hit.from_dict({**self.docs[pmid], "pmid": pmid})
                hit.rank = rank
                hits.append(hit)
        return hits


class SearchFnHits:
    """Call WS2's search() directly. spec = 'package.module:function'."""

    def __init__(self, spec: str, k: int = 8):
        module_name, _, fn_name = spec.partition(":")
        self.fn = getattr(importlib.import_module(module_name), fn_name or "search")
        self.k = k
        self.params = set(inspect.signature(self.fn).parameters)

    def __call__(self, rec: QuestionRecord) -> list[Hit]:
        kwargs = {}
        if "k" in self.params:
            kwargs["k"] = self.k
        if "cutoff_year" in self.params:
            kwargs["cutoff_year"] = rec.cutoff_year
        out = self.fn(rec.question, **kwargs)
        return [Hit.from_dict(h if isinstance(h, dict) else vars(h)) for h in out][: self.k]


class FileHits:
    def __init__(self, path: str | Path):
        self.data = load_hits(path)

    def __call__(self, rec: QuestionRecord) -> list[Hit]:
        return self.data.get(str(rec.id), [])


def load_hits(path: str | Path) -> dict[str, list[Hit]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for qid, value in raw.items():
        hits = value["hits"] if isinstance(value, dict) else value
        out[str(qid)] = [Hit.from_dict(h) for h in hits]
    return out


def build_hits(records: list[QuestionRecord], provider, out_path: str | Path | None = None,
               progress: bool = True) -> dict:
    result = {}
    for i, rec in enumerate(records, 1):
        hits = provider(rec)
        result[rec.id] = {"question": rec.question, "hits": [h.to_dict() for h in hits]}
        if progress:
            print(f"[{i}/{len(records)}] {rec.id}: {len(hits)} hits", flush=True)
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    return result
