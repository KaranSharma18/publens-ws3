"""BioASQ Task B data: load, normalize, split.

A BioASQ question looks like:
    {"id": "...", "type": "yesno|factoid|list|summary", "body": "<question>",
     "documents": ["http://www.ncbi.nlm.nih.gov/pubmed/15858239", ...],
     "snippets": [{"text": "...", "document": "<pubmed url>", "beginSection": "abstract",
                   "endSection": "abstract", "offsetInBeginSection": 417, ...}],
     "ideal_answer": ["..."], "exact_answer": ...}
"""
from __future__ import annotations

import csv
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..text_utils import normalize_pmid


@dataclass
class QuestionRecord:
    id: str
    question: str
    type: str = ""
    gold_pmids: list[str] = field(default_factory=list)
    snippets: list[dict] = field(default_factory=list)
    ideal_answer: str | None = None
    exact_answer: Any = None
    keywords: str | None = None
    cutoff_year: int | None = None
    split: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "QuestionRecord":
        if "body" in d and "question" not in d:          # raw BioASQ entry
            return normalize_question(d)
        known = {f for f in cls.__dataclass_fields__}
        data = {k: v for k, v in d.items() if k in known}
        data["id"] = str(data.get("id") or d.get("qid"))
        data["question"] = data.get("question") or d.get("text") or ""
        return cls(**data)


def _pmid_from_url(url: str) -> str | None:
    if not url:
        return None
    return normalize_pmid(str(url).rstrip("/").rsplit("/", 1)[-1])


def normalize_question(q: dict) -> QuestionRecord:
    gold: list[str] = []
    for url in q.get("documents") or []:
        pmid = _pmid_from_url(url)
        if pmid and pmid not in gold:
            gold.append(pmid)
    snippets = []
    for s in q.get("snippets") or []:
        snippets.append({
            "text": (s.get("text") or "").strip(),
            "pmid": _pmid_from_url(s.get("document", "")),
            "begin_section": s.get("beginSection"),
            "end_section": s.get("endSection"),
            "offset_begin": s.get("offsetInBeginSection"),
            "offset_end": s.get("offsetInEndSection"),
        })
    ideal = q.get("ideal_answer")
    if isinstance(ideal, list):
        ideal = ideal[0] if ideal else None
    return QuestionRecord(id=str(q.get("id")), question=(q.get("body") or "").strip(),
                          type=q.get("type", ""), gold_pmids=gold, snippets=snippets,
                          ideal_answer=ideal, exact_answer=q.get("exact_answer"))


def load_raw_bioasq(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return data["questions"] if isinstance(data, dict) and "questions" in data else data


def load_questions(path: str | Path) -> list[QuestionRecord]:
    """Load questions from a raw BioASQ file, a file written by `ws3 prepare-bioasq`, or a
    simple list like data/dev_questions.json ({id, question, keywords})."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict) and "questions" in data:
        data = data["questions"]
    if isinstance(data, dict):           # {qid: {...}}
        data = [{"id": k, **v} for k, v in data.items()]
    return [QuestionRecord.from_dict(d) for d in data]


def save_questions(records: list[QuestionRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump([r.to_dict() for r in records], fh, indent=2, ensure_ascii=False)


def split_questions(raw: list[dict], seed: int = 42, n_dev: int = 50,
                    n_test: int = 350) -> tuple[list[dict], list[dict]]:
    """Same recipe as the team plan: shuffle with a fixed seed, first n_dev = dev,
    next n_test = test."""
    items = list(raw)
    random.Random(seed).shuffle(items)
    return items[:n_dev], items[n_dev:n_dev + n_test]


def _read_split_file(path: str | Path) -> dict[str, str]:
    """WS1's split: JSON {"dev": [ids], "test": [ids]} or a TSV/CSV with qid + split columns."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {str(q): split for split, ids in data.items() for q in ids}
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter=delimiter))
    qcol = next(c for c in rows[0] if c.lower() in ("qid", "id", "question_id"))
    scol = next(c for c in rows[0] if c.lower() == "split")
    return {str(r[qcol]): r[scol].strip().lower() for r in rows}


def prepare_bioasq(bioasq_path: str | Path, out_dir: str | Path, seed: int = 42,
                   n_dev: int = 50, n_test: int = 350, n_ws3: int = 50,
                   split_file: str | Path | None = None) -> dict:
    raw = load_raw_bioasq(bioasq_path)
    if split_file:
        assignment = _read_split_file(split_file)
        dev_raw = [q for q in raw if assignment.get(str(q.get("id"))) == "dev"]
        test_raw = [q for q in raw if assignment.get(str(q.get("id"))) == "test"]
    else:
        dev_raw, test_raw = split_questions(raw, seed, n_dev, n_test)
    dev = [normalize_question(q) for q in dev_raw]
    test = [normalize_question(q) for q in test_raw]
    for r in dev:
        r.split = "dev"
    for r in test:
        r.split = "test"
    ws3 = test[:n_ws3]
    out = Path(out_dir)
    save_questions(dev, out / "dev.json")
    save_questions(test, out / "test.json")
    save_questions(ws3, out / f"ws3_test{n_ws3}.json")
    manifest = {
        "source": str(bioasq_path), "n_source_questions": len(raw), "seed": seed,
        "split_file": str(split_file) if split_file else None,
        "n_dev": len(dev), "n_test": len(test), "n_ws3_test": len(ws3),
        "dev_ids": [r.id for r in dev], "ws3_test_ids": [r.id for r in ws3],
        "types_ws3_test": {t: sum(r.type == t for r in ws3) for t in sorted({r.type for r in ws3})},
    }
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
