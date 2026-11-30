"""Build a PubLens corpus folder from BioASQ questions + PubMed abstracts.

BioASQ files list the gold PubMed articles for each question (as URLs) but not their text, so
the abstracts are fetched from PubMed (E-utilities, cached on disk).

The corpus has three kinds of documents:
  gold        the expert-chosen articles of the benchmark questions (these define the qrels)
  background  gold articles of *other* BioASQ questions: realistic biomedical distractors
  topic       PubMed Best Match results for plain-language demo questions (optional)

Output (same layout as WS2's dataset_slice.py, plus BioASQ extras):
  documents.jsonl  queries.json  qrels.json  questions.json  manifest.json
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from publens_ws3.data.bioasq import load_questions, load_raw_bioasq
from publens_ws3.text_utils import question_to_keywords

from .pubmed import PubMed


def _pmid(url: str) -> str:
    return str(url).rstrip("/").rsplit("/", 1)[-1].strip()


def _gold(q: dict) -> list[str]:
    return list(dict.fromkeys(_pmid(u) for u in q.get("documents") or [] if _pmid(u).isdigit()))


def build_bioasq_corpus(bioasq: str | Path, out_dir: str | Path, question_files=None,
                        n_questions: int = 50, background: int = 3000, topics: str | Path | None = None,
                        topic_docs: int = 30, seed: int = 42, cache_dir: str | Path = "cache/publens/pubmed",
                        name: str = "BioASQ demo corpus", log=print) -> dict:
    raw = load_raw_bioasq(bioasq)
    by_id = {str(q.get("id")): q for q in raw}
    rng = random.Random(seed)

    # 1. benchmark questions: from the given question files, else a seeded sample
    if question_files:
        ids: list[str] = []
        for f in question_files:
            ids.extend(r.id for r in load_questions(f))
        ids = [i for i in dict.fromkeys(ids) if i in by_id]
    else:
        shuffled = list(by_id)
        rng.shuffle(shuffled)
        ids = shuffled[:n_questions]
    bench = [by_id[i] for i in ids if _gold(by_id[i])]
    gold_pmids = list(dict.fromkeys(p for q in bench for p in _gold(q)))
    log(f"benchmark questions: {len(bench)} with {len(gold_pmids)} gold articles")

    # 2. background: gold articles of other questions, in a seeded random order
    others = [q for q in raw if str(q.get("id")) not in set(ids)]
    rng.shuffle(others)
    taken = set(gold_pmids)
    background_pmids: list[str] = []
    for q in others:
        if len(background_pmids) >= background:
            break
        for p in _gold(q):
            if p not in taken and len(background_pmids) < background:
                taken.add(p)
                background_pmids.append(p)
    log(f"background articles: {len(background_pmids)}")

    client = PubMed(cache_dir)

    # 3. topic documents for plain-language demo questions (PubMed Best Match on keywords)
    topic_pmids: list[str] = []
    topic_list: list[dict] = []
    if topics and topic_docs > 0:
        for t in json.loads(Path(topics).read_text(encoding="utf-8")):
            question = t.get("question") or t.get("body") or ""
            term = t.get("keywords") or question_to_keywords(question)
            found = client.esearch(term, retmax=topic_docs)
            topic_list.append({"id": t.get("id"), "question": question, "keywords": term,
                               "pmids": found})
            for p in found:
                if p not in taken:
                    taken.add(p)
                    topic_pmids.append(p)
        log(f"topic articles: {len(topic_pmids)} for {len(topic_list)} plain-language questions")

    # 4. fetch every abstract (cached; ~200 per request)
    wanted = gold_pmids + background_pmids + topic_pmids
    log(f"fetching {len(wanted)} PubMed records (cached ones are reused)...")
    started = time.time()
    records = client.efetch(wanted, progress=lambda d, n: log(f"  fetched {d}/{n} new records"))
    log(f"  done in {time.time() - started:.0f}s")

    origin = {p: "gold" for p in gold_pmids}
    origin.update({p: "background" for p in background_pmids})
    origin.update({p: "topic" for p in topic_pmids})
    docs = []
    for p in wanted:
        rec = records.get(p)
        if not rec or not (rec.get("title") or rec.get("text")):
            continue
        docs.append({**rec, "origin": origin[p]})
    present = {d["doc_id"] for d in docs}

    # 5. queries, qrels and BioASQ extras for the benchmark questions
    queries, qrels, questions = {}, {}, []
    for q in bench:
        qid = str(q["id"])
        gold = [p for p in _gold(q) if p in present]
        if not gold:
            continue
        queries[qid] = q["body"].strip()
        qrels[qid] = {p: 1 for p in gold}
        ideal = q.get("ideal_answer")
        questions.append({"id": qid, "question": q["body"].strip(), "type": q.get("type", ""),
                          "gold_pmids": gold,
                          "ideal_answer": ideal[0] if isinstance(ideal, list) and ideal else ideal,
                          "exact_answer": q.get("exact_answer")})

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "documents.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    (out / "queries.json").write_text(json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "qrels.json").write_text(json.dumps(qrels, indent=2), encoding="utf-8")
    (out / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    counts = {k: sum(1 for d in docs if d["origin"] == k) for k in ("gold", "background", "topic")}
    manifest = {
        "name": name,
        "description": ("Gold PubMed articles of BioASQ benchmark questions, distractor articles "
                        "from other BioASQ questions, and PubMed results for plain-language "
                        "demo questions. Abstracts fetched from PubMed E-utilities."),
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "source": str(bioasq),
        "seed": seed,
        "question_files": [str(f) for f in question_files or []],
        "documents": len(docs),
        "queries": len(queries),
        "qrel_judgments": sum(len(v) for v in qrels.values()),
        "gold_documents": counts["gold"],
        "background_documents": counts["background"],
        "topic_documents": counts["topic"],
        "missing_from_pubmed": len(wanted) - len(docs),
        "topics": topic_list,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                                       encoding="utf-8")
    log(f"wrote {out}: {len(docs)} documents ({counts}), {len(queries)} benchmark questions")
    return manifest
