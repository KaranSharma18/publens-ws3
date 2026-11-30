"""A search corpus on disk: the folder PubLens indexes and serves.

Expected layout. These are the same files WS2's `dataset_slice.py` writes, so a teammate's slice
(NFCorpus, or the BioASQ subset) drops in unchanged:

    corpora/<name>/
        documents.jsonl   REQUIRED  one JSON object per line: {"doc_id", "title", "text", ...}
        queries.json      optional  {"qid": "question text", ...}
        qrels.json        optional  {"qid": {"doc_id": grade, ...}, ...}    grade > 0 = relevant
        questions.json    optional  BioASQ questions (raw BioASQ JSON or `ws3 prepare-bioasq`
                                    output): adds expert answers and question types
        manifest.json     optional  free-form metadata shown on the About page

Also accepted, so nothing has to be converted by hand:
  * BEIR layout: corpus.jsonl (`_id`, `title`, `text`, `metadata`), queries.jsonl, qrels/test.tsv
  * TREC qrels (`qid 0 docid grade`) and JSON lists instead of JSON lines
  * field aliases: pmid/_id/id/docid for doc_id, abstract/contents/body for text
  * no queries/qrels files: they are derived from questions.json when it has gold documents
Extra fields on a document (year, journal, authors, mesh, publication_types, doi, sections)
are kept and shown in the UI.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

LOADER_VERSION = 1

DOC_FILES = ("documents.jsonl", "corpus.jsonl", "docs.jsonl", "documents.json", "corpus.json")
QUERY_FILES = ("queries.json", "queries.jsonl", "topics.json")
QREL_FILES = ("qrels.json", "qrels.tsv", "qrels/test.tsv", "qrels.txt", "qrels/test.txt",
              "qrels.trec")
QUESTION_FILES = ("questions.json", "bioasq.json", "questions.jsonl")

_ID_KEYS = ("doc_id", "pmid", "_id", "id", "docid", "PMID")
_TITLE_KEYS = ("title", "Title", "article_title")
_TEXT_KEYS = ("text", "abstract", "contents", "body", "Abstract")
_QID_KEYS = ("qid", "id", "_id", "query_id", "query-id")
_QTEXT_KEYS = ("text", "question", "body", "query", "title")


class CorpusError(ValueError):
    """The corpus folder is missing or malformed. The message says how to fix it."""


def normalize_query(text: str) -> str:
    """Key used to recognise a typed question as a benchmark question."""
    return re.sub(r"\s+", " ", (text or "").strip().lower()).rstrip(" ?.!")


def _first(d: dict, keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None


def _to_year(value: Any) -> int | None:
    if value in (None, ""):
        return None
    m = re.search(r"(1[89]\d\d|20\d\d)", str(value))
    return int(m.group(1)) if m else None


def normalize_doc(raw: dict) -> dict:
    """Any reasonable document record -> {"doc_id", "title", "text", ...extras}."""
    if not isinstance(raw, dict):
        raise CorpusError(f"Document is not a JSON object: {str(raw)[:120]}")
    doc_id = _first(raw, _ID_KEYS)
    if doc_id is None:
        raise CorpusError(f"Document has no id field ({'/'.join(_ID_KEYS)}): {str(raw)[:160]}")
    title = _first(raw, _TITLE_KEYS) or ""
    text = _first(raw, _TEXT_KEYS) or ""
    if isinstance(text, list):          # sectioned abstract given as a list
        text = " ".join(str(t.get("text", t)) if isinstance(t, dict) else str(t) for t in text)
    doc = {"doc_id": str(doc_id).strip(), "title": str(title).strip(), "text": str(text).strip()}
    used = set(_ID_KEYS) | set(_TITLE_KEYS) | set(_TEXT_KEYS)
    extras = {k: v for k, v in raw.items() if k not in used and k != "metadata"}
    if isinstance(raw.get("metadata"), dict):
        extras = {**raw["metadata"], **extras}
    for key in ("year", "pub_year", "pubdate", "date", "publication_year"):
        if key in extras:
            year = _to_year(extras[key])
            if year:
                doc["year"] = year
                break
    for key, value in extras.items():
        if key not in ("pub_year", "pubdate", "publication_year") and key not in doc:
            doc[key] = value
    return doc


def _json_lines(path: Path, text: str) -> list[Any]:
    records = []
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise CorpusError(f"{path.name}:{i}: invalid JSON ({exc})") from exc
    return records


def _read_records(path: Path) -> list[Any]:
    """JSON lines, a JSON list, or a JSON object of objects."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix == ".jsonl":
        return _json_lines(path, text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return _json_lines(path, text)      # JSON lines saved with a .json extension
    if isinstance(data, dict):
        for key in ("documents", "docs", "corpus", "questions", "queries"):
            if isinstance(data.get(key), list):
                return data[key]
        return [{"_key": k, **v} if isinstance(v, dict) else {"_key": k, "_value": v}
                for k, v in data.items()]
    if isinstance(data, list):
        return data
    raise CorpusError(f"{path.name}: expected JSON lines, a list or an object")


def _find(folder: Path, names: tuple[str, ...]) -> Path | None:
    for name in names:
        p = folder / name
        if p.exists():
            return p
    return None


def file_fingerprint(path: Path) -> str:
    h = hashlib.sha256()
    h.update(f"loader-v{LOADER_VERSION}".encode())
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


# ------------------------------------------------------------------------------- queries
def _read_queries(path: Path) -> dict[str, str]:
    queries: dict[str, str] = {}
    for rec in _read_records(path):
        if not isinstance(rec, dict):
            continue
        if "_value" in rec:                     # {"qid": "text"}
            queries[str(rec["_key"])] = str(rec["_value"]).strip()
            continue
        qid = _first(rec, _QID_KEYS) or rec.get("_key")
        text = _first(rec, _QTEXT_KEYS)
        if qid is not None and text:
            queries[str(qid)] = str(text).strip()
    return queries


# --------------------------------------------------------------------------------- qrels
def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, dict):
            for qid, judged in data.items():
                if isinstance(judged, dict):
                    qrels[str(qid)] = {str(d): int(g) for d, g in judged.items()}
                elif isinstance(judged, list):      # {"qid": ["doc", ...]} = all relevant
                    qrels[str(qid)] = {str(d): 1 for d in judged}
            return qrels
        for rec in data:                            # [{"query_id", "doc_id", "relevance"}]
            qid = _first(rec, ("query_id", "qid", "query-id"))
            doc = _first(rec, ("doc_id", "corpus_id", "corpus-id", "docid", "pmid"))
            grade = _first(rec, ("relevance", "score", "grade", "label"))
            if qid is not None and doc is not None:
                qrels.setdefault(str(qid), {})[str(doc)] = int(grade if grade is not None else 1)
        return qrels
    with open(path, encoding="utf-8-sig", newline="") as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    if not lines:
        return qrels
    if "\t" in lines[0]:
        rows = list(csv.reader(lines, delimiter="\t"))
    else:
        rows = [ln.split() for ln in lines]
    if rows and not rows[0][-1].lstrip("-").isdigit():  # header row (BEIR: query-id corpus-id score)
        rows = rows[1:]
    for row in rows:
        if len(row) == 3:            # BEIR: qid docid grade
            qid, doc, grade = row
        elif len(row) >= 4:          # TREC: qid iter docid grade
            qid, _, doc, grade = row[:4]
        else:
            continue
        qrels.setdefault(str(qid), {})[str(doc)] = int(float(grade))
    return qrels


# ----------------------------------------------------------------------- BioASQ extras
def _pmid_from_url(value: Any) -> str:
    return str(value).rstrip("/").rsplit("/", 1)[-1].strip()


def _read_questions(path: Path) -> dict[str, dict]:
    """BioASQ questions (raw or `ws3 prepare-bioasq` format) -> {qid: extras}."""
    out: dict[str, dict] = {}
    for rec in _read_records(path):
        if not isinstance(rec, dict):
            continue
        qid = rec.get("id") or rec.get("qid") or rec.get("_key")
        body = rec.get("body") or rec.get("question") or rec.get("text")
        if not qid or not body:
            continue
        gold = rec.get("gold_pmids")
        if gold is None and rec.get("documents"):
            gold = [_pmid_from_url(u) for u in rec["documents"]]
        ideal = rec.get("ideal_answer")
        if isinstance(ideal, list):
            ideal = ideal[0] if ideal else None
        out[str(qid)] = {"question": str(body).strip(), "type": rec.get("type") or "",
                         "ideal_answer": ideal, "exact_answer": rec.get("exact_answer"),
                         "gold": [str(g) for g in (gold or [])]}
    return out


# --------------------------------------------------------------------------------- corpus
@dataclass
class Corpus:
    name: str
    path: Path
    docs: list[dict]
    queries: dict[str, str] = field(default_factory=dict)
    qrels: dict[str, dict[str, int]] = field(default_factory=dict)
    questions: dict[str, dict] = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    fingerprint: str = ""
    files: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def __post_init__(self):
        self.position = {d["doc_id"]: i for i, d in enumerate(self.docs)}
        self._query_index = {normalize_query(t): q for q, t in self.queries.items()}

    def __len__(self) -> int:
        return len(self.docs)

    def doc(self, doc_id: str) -> dict | None:
        i = self.position.get(str(doc_id))
        return None if i is None else self.docs[i]

    def find_query(self, text: str) -> str | None:
        return self._query_index.get(normalize_query(text))

    def relevant(self, qid: str | None) -> dict[str, int]:
        if not qid:
            return {}
        return {d: g for d, g in self.qrels.get(qid, {}).items() if g > 0}

    @property
    def benchmark_qids(self) -> list[str]:
        """Questions that have at least one relevant document in the corpus."""
        return [q for q in self.queries if any(d in self.position for d in self.relevant(q))]

    def stats(self) -> dict:
        years = [d["year"] for d in self.docs if isinstance(d.get("year"), int)]
        return {
            "name": self.manifest.get("name") or self.name,
            "folder": self.name,
            "path": str(self.path),
            "documents": len(self.docs),
            "with_abstract": sum(1 for d in self.docs if d["text"]),
            "queries": len(self.queries),
            "benchmark_queries": len(self.benchmark_qids),
            "qrels": sum(len(v) for v in self.qrels.values()),
            "has_expert_answers": any(q.get("ideal_answer") for q in self.questions.values()),
            "numeric_ids": all(d["doc_id"].isdigit() for d in self.docs[:200]),
            "year_range": [min(years), max(years)] if years else None,
            "fingerprint": self.fingerprint,
            "files": self.files,
            "manifest": self.manifest,
            "warnings": self.warnings,
        }

    # -- loading ----------------------------------------------------------------------
    @classmethod
    def load(cls, folder: str | Path) -> "Corpus":
        folder = Path(folder)
        if folder.is_file():           # a documents file given directly
            doc_path, folder = folder, folder.parent
        else:
            if not folder.exists():
                raise CorpusError(
                    f"Corpus folder not found: {folder}\n"
                    "Create it with `uv run publens build-corpus ...`, or point --corpus at a "
                    "folder containing documents.jsonl.")
            doc_path = _find(folder, DOC_FILES)
        if doc_path is None:
            hint = ""
            if _find(folder, QUESTION_FILES):
                hint = ("\nThis folder has BioASQ questions but no abstracts. Fetch them with:\n"
                        f"  uv run publens build-corpus --bioasq {folder / 'questions.json'} "
                        f"--out {folder}")
            raise CorpusError(f"No documents file in {folder} (expected one of "
                              f"{', '.join(DOC_FILES)}).{hint}")

        warnings: list[str] = []
        docs: list[dict] = []
        seen: set[str] = set()
        duplicates = 0
        for raw in _read_records(doc_path):
            if isinstance(raw, dict) and "_key" in raw:      # {"<id>": {...}} object layout
                raw = {"doc_id": raw.pop("_key"), **raw}
            doc = normalize_doc(raw)
            if doc["doc_id"] in seen:
                duplicates += 1
                continue
            if not doc["title"] and not doc["text"]:
                continue
            seen.add(doc["doc_id"])
            docs.append(doc)
        if not docs:
            raise CorpusError(f"{doc_path} contains no documents with a title or text")
        if duplicates:
            warnings.append(f"{duplicates} duplicate document ids were skipped")

        files = {"documents": doc_path.name}
        questions: dict[str, dict] = {}
        q_path = _find(folder, QUESTION_FILES)
        if q_path:
            questions = _read_questions(q_path)
            files["questions"] = q_path.name
        queries: dict[str, str] = {}
        path = _find(folder, QUERY_FILES)
        if path:
            queries = _read_queries(path)
            files["queries"] = path.name
        elif questions:
            queries = {q: v["question"] for q, v in questions.items()}
            files["queries"] = f"{q_path.name} (derived)"
        qrels: dict[str, dict[str, int]] = {}
        path = _find(folder, QREL_FILES)
        if path:
            qrels = _read_qrels(path)
            files["qrels"] = str(path.relative_to(folder))
        elif questions:
            present = set(seen)
            missing = 0
            for qid, q in questions.items():
                gold = [g for g in q["gold"] if g in present]
                missing += len(q["gold"]) - len(gold)
                if gold:
                    qrels[qid] = {g: 1 for g in gold}
            files["qrels"] = f"{q_path.name} (derived from gold documents)"
            if missing:
                warnings.append(f"{missing} gold documents are not in the corpus and were left "
                                "out of the derived qrels")
        unjudged = [q for q in queries if q not in qrels]
        if qrels and unjudged:
            warnings.append(f"{len(unjudged)} queries have no qrels (no gold labels for them)")
        absent = {d for judged in qrels.values() for d, g in judged.items() if g > 0} - seen
        if absent:
            warnings.append(f"{len(absent)} relevant documents in the qrels are not in "
                            f"{doc_path.name}; they count as misses in the metrics")
        manifest = {}
        if (folder / "manifest.json").exists():
            try:
                manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                warnings.append("manifest.json is not valid JSON; ignored")
        return cls(name=folder.name, path=folder, docs=docs, queries=queries, qrels=qrels,
                   questions=questions, manifest=manifest if isinstance(manifest, dict) else {},
                   fingerprint=file_fingerprint(doc_path), files=files, warnings=warnings)
