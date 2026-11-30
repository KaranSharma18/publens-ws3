"""`publens eval`: score every retrieval stage on the corpus's benchmark questions.

Produces the same table as WS2's pipeline.py (nDCG@10, MRR@10, Recall@100 per stage), plus
P@10 and Recall@10, TREC run files for each stage, and per-question numbers. Run it on the
final BioASQ subset to get the retrieval numbers for the report.

The cross-encoder stage re-scores the top `rerank_depth` fused candidates; documents below that
keep their fused order (exactly what the live app does). WS2's run re-scored *all* candidates
("--rerank-depth all"): use that on small slices to reproduce their setting.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import metrics
from .retrieval.fusion import reciprocal_rank_fusion

STAGES = ("BM25", "MedCPT", "RRF", "Cross-encoder")


def _write_trec(path: Path, run: dict[str, list[tuple[str, float]]], tag: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for qid, rows in run.items():
            for rank, (doc, score) in enumerate(rows, 1):
                fh.write(f"{qid} Q0 {doc} {rank} {score:.8f} {tag}\n")


def evaluate(engine, rerank_depth: int | str = 100, first_stage_depth: int = 1000,
             rrf_k: int = 60, limit: int | None = None, out_dir: str | Path | None = None,
             log=print) -> dict:
    corpus = engine.corpus
    qids = corpus.benchmark_qids[:limit] if limit else corpus.benchmark_qids
    if not qids:
        raise ValueError(f"Corpus '{corpus.name}' has no queries with relevant documents "
                         "(queries.json + qrels.json), so there is nothing to evaluate.")
    started = time.time()
    log(f"[eval] {len(qids)} questions, {len(corpus)} documents, first-stage depth "
        f"{first_stage_depth}, RRF k={rrf_k}, rerank depth {rerank_depth}")
    vectors = engine.encoder.encode_queries([corpus.queries[q] for q in qids])
    runs: dict[str, dict[str, list[tuple[str, float]]]] = {s: {} for s in STAGES}
    seconds = {s: 0.0 for s in STAGES}
    pairs = cached = 0
    for i, qid in enumerate(qids):
        query = corpus.queries[qid]
        t = time.perf_counter()
        bm25 = engine.bm25_ranking(query, first_stage_depth)
        seconds["BM25"] += time.perf_counter() - t
        t = time.perf_counter()
        dense = engine.dense_ranking(query, first_stage_depth, vector=vectors[i])
        seconds["MedCPT"] += time.perf_counter() - t
        t = time.perf_counter()
        fused = reciprocal_rank_fusion([[d for d, _ in bm25], [d for d, _ in dense]], rrf_k)
        seconds["RRF"] += time.perf_counter() - t
        depth = len(fused) if rerank_depth == "all" else int(rerank_depth)
        t = time.perf_counter()
        head, n_cached = engine.rerank(query, [d for d, _ in fused[:depth]])
        seconds["Cross-encoder"] += time.perf_counter() - t
        pairs += len(head)
        cached += n_cached
        floor = min((s for _, s in head), default=0.0)
        # Below the re-ranked head, documents keep their fused order; their scores are written
        # under the head's lowest score so the TREC file stays sorted.
        tail = [(d, floor - 1.0 - j * 1e-6) for j, (d, _) in enumerate(fused[depth:])]
        runs["BM25"][qid], runs["MedCPT"][qid] = bm25, dense
        runs["RRF"][qid], runs["Cross-encoder"][qid] = fused, head + tail
        elapsed = time.time() - started
        log(f"  [{i + 1}/{len(qids)}] {qid}: re-ranked {len(head)} ({n_cached} cached), "
            f"~{elapsed / (i + 1) * (len(qids) - i - 1) / 60:.1f} min left")

    qrels = {q: corpus.qrels[q] for q in qids}
    table = {s: metrics.evaluate_run({q: [d for d, _ in rows] for q, rows in runs[s].items()}, qrels)
             for s in STAGES}
    per_query = {q: {s: metrics.query_scorecard([d for d, _ in runs[s][q]], qrels[q])
                     for s in STAGES} for q in qids}
    relevant = {d for q in qids for d, g in qrels[q].items() if g > 0}
    report = {
        "corpus": corpus.name, "corpus_name": corpus.manifest.get("name", corpus.name),
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "documents": len(corpus), "queries": len(qids), "relevant_documents": len(relevant),
        "qrel_judgments": sum(len(qrels[q]) for q in qids),
        "settings": {"first_stage_depth": first_stage_depth, "rrf_k": rrf_k,
                     "rerank_depth": rerank_depth, "precision": engine.settings.retrieval.precision,
                     "device": str(engine.device), "threads": engine.threads},
        "metrics": table,
        "stage_seconds": {s: round(v, 2) for s, v in seconds.items()},
        "cross_encoder_pairs": pairs, "cross_encoder_cached": cached,
        "elapsed_seconds": round(time.time() - started, 1),
        "per_query": per_query,
    }
    report["markdown"] = to_markdown(report)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M")
        tags = {"BM25": "bm25s", "MedCPT": "medcpt", "RRF": "rrf", "Cross-encoder": "medcpt-cross-encoder"}
        for s in STAGES:
            _write_trec(out / f"{stamp}-{tags[s]}.trec", runs[s], tags[s])
        text = json.dumps(report, indent=2)
        (out / f"{stamp}-eval.json").write_text(text, encoding="utf-8")
        (out / "latest.json").write_text(text, encoding="utf-8")
        (out / f"{stamp}-eval.md").write_text(report["markdown"], encoding="utf-8")
        report["written_to"] = str(out)
    return report


def to_markdown(report: dict) -> str:
    lines = [f"# PubLens retrieval evaluation: {report['corpus_name']}", "",
             "| Pipeline | nDCG@10 | MRR@10 | Recall@100 | P@10 | Recall@10 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for stage in STAGES:
        m = report["metrics"][stage]
        lines.append(f"| {stage} | {m['nDCG@10']:.5f} | {m['MRR@10']:.5f} | {m['Recall@100']:.5f} "
                     f"| {m['P@10']:.5f} | {m['Recall@10']:.5f} |")
    s = report["settings"]
    lines += ["", "Run details:", "",
              f"- Corpus: {report['corpus']} ({report['documents']} documents)",
              f"- Queries: {report['queries']} (relevant documents: {report['relevant_documents']}, "
              f"qrel judgments: {report['qrel_judgments']})",
              f"- First-stage depth: {s['first_stage_depth']}, RRF k: {s['rrf_k']}, "
              f"cross-encoder re-ranks the top {s['rerank_depth']} fused candidates",
              f"- Hardware: {s['device']}, {s['threads']} threads, {s['precision']}",
              f"- Elapsed: {report['elapsed_seconds']} s (cross-encoder pairs: "
              f"{report['cross_encoder_pairs']}, cached: {report['cross_encoder_cached']})",
              f"- Created: {report['created']}", "",
              "Metrics: nDCG with linear gain (ranx default), relevant = grade >= 1, averaged over "
              "questions that have at least one relevant document."]
    return "\n".join(lines) + "\n"
