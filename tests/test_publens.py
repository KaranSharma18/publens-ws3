"""Tests for the PubLens product (retrieval engine, corpus loader, service, API).

All offline: the MedCPT models are replaced by small deterministic fakes, so no download and no
GPU are needed. The parity tests import WS2's own scripts from isr_publens-main/ and check that
the product reproduces their rankings exactly.
"""
from __future__ import annotations

import importlib
import json
import sys
import types
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
WS2 = ROOT / "isr_publens-main"

from publens import metrics  # noqa: E402
from publens.corpus import Corpus, CorpusError, normalize_doc  # noqa: E402
from publens.retrieval.bm25 import BM25Index, top_indices  # noqa: E402
from publens.retrieval.fusion import reciprocal_rank_fusion  # noqa: E402
from publens.retrieval.rerank import CrossEncoderReranker  # noqa: E402
from publens.service import alias_hits, unalias  # noqa: E402
from publens.settings import Settings, load_settings  # noqa: E402


# --------------------------------------------------------------------------- model fakes
def _tokens(text: str) -> list[str]:
    return [t for t in "".join(c.lower() if c.isalnum() else " " for c in text).split() if len(t) > 2]


def _embed(text: str) -> np.ndarray:
    v = np.zeros(768, dtype=np.float32)
    for t in _tokens(text):
        v[zlib.crc32(t.encode()) % 768] += 1.0
    return v if v.any() else v + 1e-3


class FakeEnc(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    """Stands in for both MedCPT tokenizers: single texts or (title, abstract) pairs."""

    def __call__(self, a, b=None, **kw):
        texts = [f"{x} {y}" for x, y in zip(a, b)] if b is not None else list(a)
        if not kw.get("return_tensors"):
            return {"input_ids": [t.split() for t in texts]}
        return FakeEnc(texts=texts)


class FakeEncoder:
    def __call__(self, texts):
        vecs = torch.tensor(np.stack([_embed(t) for t in texts]))
        return SimpleNamespace(last_hidden_state=vecs[:, None, :])


class FakeCrossTokenizer:
    def __call__(self, queries, passages, **kw):
        return FakeEnc(q=list(queries), p=list(passages))


class FakeCross:
    """Relevance logit = number of query words in the passage (deterministic)."""

    def eval(self):
        return self

    def __call__(self, q, p):
        scores = [[float(len(set(_tokens(a)) & set(_tokens(b))))] for a, b in zip(q, p)]
        return SimpleNamespace(logits=torch.tensor(scores))


def fake_load_model(repo_id, kind, device):
    return (FakeCrossTokenizer(), FakeCross()) if kind == "cross" else (FakeTokenizer(), FakeEncoder())


@pytest.fixture
def fake_models(monkeypatch):
    for mod in ("publens.retrieval.dense", "publens.retrieval.rerank", "publens.retrieval.engine"):
        monkeypatch.setattr(f"{mod}.load_model", fake_load_model)


# ------------------------------------------------------------------------------ corpora
DOCS = [
    {"doc_id": "1001", "title": "Metformin and colorectal cancer risk in type 2 diabetes",
     "text": "Metformin use was associated with a lower risk of colorectal cancer in diabetic patients.", "year": 2015},
    {"doc_id": "1002", "title": "Statins after cardiac surgery",
     "text": "Statin therapy reduced postoperative atrial fibrillation after coronary artery bypass surgery.", "year": 2012},
    {"doc_id": "1003", "title": "Vitamin D and fractures",
     "text": "Vitamin D supplementation alone did not prevent hip fractures in older adults.", "year": 2019},
    {"doc_id": "1004", "title": "Aspirin for primary prevention",
     "text": "Aspirin reduced myocardial infarction but increased major bleeding in people without heart disease.", "year": 2018},
    {"doc_id": "1005", "title": "Diabetes drugs and cancer incidence",
     "text": "Glucose lowering drugs including metformin and insulin were studied for cancer incidence.", "year": 2010},
    {"doc_id": "1006", "title": "Exercise for depression",
     "text": "Aerobic exercise improved depressive symptoms compared with control in adults.", "year": 2021},
    {"doc_id": "1007", "title": "Probiotics and antibiotic diarrhea",
     "text": "Probiotics lowered the risk of antibiotic associated diarrhea in children.", "year": 2016},
    {"doc_id": "1008", "title": "Coffee and blood pressure",
     "text": "Habitual coffee consumption was not associated with hypertension risk.", "year": 2017},
    {"doc_id": "1009", "title": "Colon cancer screening",
     "text": "Colonoscopy screening reduced colorectal cancer mortality.", "year": 2014},
    {"doc_id": "1010", "title": "", "text": "Insomnia improved with cognitive behavioral therapy in a randomized trial.", "year": 2020},
]
QUERIES = {"q1": "Does metformin lower colorectal cancer risk in diabetes?",
           "q2": "Do statins prevent atrial fibrillation after heart surgery?"}
QRELS = {"q1": {"1001": 2, "1005": 1, "1009": 0}, "q2": {"1002": 1}}


def write_corpus(folder: Path, docs=DOCS, queries=QUERIES, qrels=QRELS) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "documents.jsonl").write_text("\n".join(json.dumps(d) for d in docs) + "\n", encoding="utf-8")
    if queries is not None:
        (folder / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
    if qrels is not None:
        (folder / "qrels.json").write_text(json.dumps(qrels), encoding="utf-8")
    return folder


def make_settings(tmp_path: Path, corpus: Path, **retrieval) -> Settings:
    s = load_settings(overrides={"corpus.path": str(corpus), "corpus.index_root": str(tmp_path / "idx"),
                                 "app.cache_dir": str(tmp_path / "cache"),
                                 "app.bioasq_reference": str(tmp_path / "none.json"),
                                 "app.examples_file": str(tmp_path / "none.json")}, use_env=False)
    for k, v in retrieval.items():
        setattr(s.retrieval, k, v)
    return s


# ------------------------------------------------------------------------------ corpus
def test_corpus_loads_ws2_slice_layout(tmp_path):
    folder = write_corpus(tmp_path / "c")
    (folder / "manifest.json").write_text(json.dumps({"dataset": "x", "documents": 10}), encoding="utf-8")
    c = Corpus.load(folder)
    assert len(c) == 10 and c.name == "c"
    assert c.doc("1003")["year"] == 2019
    assert c.find_query("does metformin lower COLORECTAL cancer risk in diabetes") == "q1"
    assert c.relevant("q1") == {"1001": 2, "1005": 1}
    assert c.benchmark_qids == ["q1", "q2"]
    assert c.stats()["numeric_ids"] is True
    assert c.fingerprint and c.manifest["dataset"] == "x"


def test_corpus_loads_beir_layout_and_aliases(tmp_path):
    folder = tmp_path / "beir"
    (folder / "qrels").mkdir(parents=True)
    rows = [{"_id": "MED-1", "title": "A", "text": "alpha beta", "metadata": {"url": "http://x/1"}},
            {"_id": "MED-2", "title": "B", "text": "gamma"},
            {"_id": "MED-2", "title": "dup", "text": "dup"},
            {"_id": "MED-3", "title": "", "text": ""}]
    (folder / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (folder / "queries.jsonl").write_text(json.dumps({"_id": "PLAIN-1", "text": "alpha?"}), encoding="utf-8")
    (folder / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nPLAIN-1\tMED-1\t2\n", encoding="utf-8")
    c = Corpus.load(folder)
    assert [d["doc_id"] for d in c.docs] == ["MED-1", "MED-2"]       # duplicate + empty skipped
    assert c.doc("MED-1")["url"] == "http://x/1"
    assert c.queries == {"PLAIN-1": "alpha?"} and c.qrels == {"PLAIN-1": {"MED-1": 2}}
    assert any("duplicate" in w for w in c.warnings)
    assert normalize_doc({"pmid": 5, "abstract": "x", "pubdate": "2001 Mar"}) == \
        {"doc_id": "5", "title": "", "text": "x", "year": 2001}


def test_corpus_derives_queries_and_qrels_from_bioasq_questions(tmp_path):
    folder = write_corpus(tmp_path / "b", queries=None, qrels=None)
    (folder / "questions.json").write_text(json.dumps({"questions": [
        {"id": "Q", "body": "Metformin and cancer?", "type": "yesno", "ideal_answer": ["Yes."],
         "exact_answer": "yes", "documents": ["http://www.ncbi.nlm.nih.gov/pubmed/1001",
                                              "http://www.ncbi.nlm.nih.gov/pubmed/77777"]}]}), encoding="utf-8")
    c = Corpus.load(folder)
    assert c.queries == {"Q": "Metformin and cancer?"}
    assert c.qrels == {"Q": {"1001": 1}}                  # gold not in the corpus is left out
    assert c.questions["Q"]["ideal_answer"] == "Yes."
    assert any("not in the corpus" in w for w in c.warnings)


def test_corpus_errors_explain_the_fix(tmp_path):
    with pytest.raises(CorpusError, match="not found"):
        Corpus.load(tmp_path / "missing")
    (tmp_path / "q").mkdir()
    (tmp_path / "q" / "questions.json").write_text("[]", encoding="utf-8")
    with pytest.raises(CorpusError, match="build-corpus"):
        Corpus.load(tmp_path / "q")


def test_corpus_warns_about_relevant_docs_missing_from_documents(tmp_path):
    folder = write_corpus(tmp_path / "w", qrels={"q1": {"1001": 1, "9999": 1}, "q2": {"1002": 1}})
    c = Corpus.load(folder)
    assert any("1 relevant documents in the qrels are not in documents.jsonl" in w for w in c.warnings)


def test_trec_qrels_format(tmp_path):
    folder = write_corpus(tmp_path / "t", qrels=None)
    (folder / "qrels.txt").write_text("q1 0 1001 1\nq1 0 1002 0\n", encoding="utf-8")
    assert Corpus.load(folder).qrels == {"q1": {"1001": 1, "1002": 0}}


# ------------------------------------------------------------------------------ stages
def test_rrf_formula_and_ties():
    fused = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)
    assert [d for d, _ in fused] == ["b", "a", "c"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1][1] == pytest.approx(1 / 61) and fused[2][1] == pytest.approx(1 / 62)
    tie = reciprocal_rank_fusion([["y"], ["x"]], k=60)
    assert [d for d, _ in tie] == ["x", "y"]                          # equal scores: by id
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


def test_bm25_combines_fields_like_ws2(tmp_path):
    titles = [d["title"] for d in DOCS]
    texts = [d["text"] for d in DOCS]
    index = BM25Index.build(titles, texts, show_progress=False)
    q = "metformin colorectal cancer"
    t = index.indexes["title"].get_scores(["metformin", "colorect", "cancer"])
    x = index.indexes["text"].get_scores(["metformin", "colorect", "cancer"])
    assert np.allclose(index.scores(q), np.maximum(t, x) + 0.5 * np.minimum(t, x))
    assert index.scores("what is the").sum() == 0                     # all stopwords
    assert index.scores("zzzunknownword").sum() == 0
    assert "metformin" in index.query_terms(q)
    index.save(tmp_path / "bm25")
    again = BM25Index.load(tmp_path / "bm25", len(DOCS))
    assert np.allclose(again.scores(q), index.scores(q))
    assert list(top_indices(np.array([0.1, 3.0, 2.0]), 2)) == [1, 2]


def test_reranker_sorts_and_caches(tmp_path, fake_models):
    rr = CrossEncoderReranker("fake", torch.device("cpu"), batch_size=2,
                              cache_path=tmp_path / "scores.sqlite")
    docs = [DOCS[1], DOCS[0], DOCS[4]]
    ranked, cached = rr.rerank("metformin colorectal cancer diabetes", docs)
    assert [d for d, _ in ranked][0] == "1001" and cached == 0
    _, cached = rr.rerank("metformin colorectal cancer diabetes", docs)
    assert cached == 3
    fresh = CrossEncoderReranker("fake", torch.device("cpu"), cache_path=tmp_path / "scores.sqlite")
    assert fresh.score("metformin colorectal cancer diabetes", docs)[1] == 3   # disk cache survives


# --------------------------------------------------------------------- parity with WS2's code
@pytest.fixture
def ws2(monkeypatch):
    if not WS2.exists():
        pytest.skip("isr_publens-main/ (WS2's scripts) not present")
    monkeypatch.syspath_prepend(str(WS2))
    if "ir_datasets" not in sys.modules:            # only needed to import their scripts
        monkeypatch.setitem(sys.modules, "ir_datasets", types.ModuleType("ir_datasets"))
    for name in ("rrf", "run_utils", "dataset_slice", "cross_encoder", "bm25"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib


def test_rrf_matches_ws2_fuse_runs(ws2):
    fuse_runs = ws2.import_module("rrf").fuse_runs
    rng = np.random.default_rng(0)
    for _ in range(20):
        docs = [f"d{i}" for i in range(40)]
        a = list(rng.permutation(docs)[:25])
        b = list(rng.permutation(docs)[:30])
        theirs = fuse_runs({"q": [{"doc_id": d, "rank": i + 1} for i, d in enumerate(a)]},
                           {"q": [{"doc_id": d, "rank": i + 1} for i, d in enumerate(b)]}, 60, 50)["q"]
        ours = reciprocal_rank_fusion([a, b], 60, 50)
        assert [r["doc_id"] for r in theirs] == [d for d, _ in ours]
        assert np.allclose([r["score"] for r in theirs], [s for _, s in ours])


def test_cross_encoder_matches_ws2_rerank(ws2, fake_models):
    rerank = ws2.import_module("cross_encoder").rerank
    docs = [{"doc_id": d["doc_id"], "title": d["title"], "text": d["text"]} for d in DOCS]
    query = "metformin cancer risk diabetes drugs"
    run = {"q": [{"doc_id": d["doc_id"], "rank": i + 1, "score": 1.0 / (i + 1)} for i, d in enumerate(docs)]}
    theirs = rerank(run, {"q": query}, docs, FakeCross(), FakeCrossTokenizer(), torch.device("cpu"), 8, 3)["q"]
    ours, _ = CrossEncoderReranker("fake", torch.device("cpu"), batch_size=3).rerank(query, DOCS[:8])
    assert [r["doc_id"] for r in theirs] == [d for d, _ in ours]
    assert np.allclose([r["score"] for r in theirs], [s for _, s in ours])


def test_bm25_matches_ws2_bm25_run(ws2, tmp_path, monkeypatch, fake_models):
    """WS2's bm25.py on a slice vs the product's BM25 stage: same documents, scores and order
    (WS2 feeds RRF its run sorted by score, ties by id: run_utils.write_run)."""
    ws2_bm25 = ws2.import_module("bm25")
    run_utils = ws2.import_module("run_utils")
    monkeypatch.setattr(ws2_bm25, "INDEX_ROOT", tmp_path / "ws2_idx")
    slice_dir = write_corpus(tmp_path / "slice", docs=[{k: d[k] for k in ("doc_id", "title", "text")} for d in DOCS])
    relevant = {d for q in QRELS.values() for d, g in q.items() if g > 0}
    (slice_dir / "manifest.json").write_text(json.dumps({
        "dataset": "fake", "documents": len(DOCS), "queries": 2, "relevant_documents": len(relevant),
        "background_documents": len(DOCS) - len(relevant), "query_ids": ["q1", "q2"],
        "qrel_judgments": 4}), encoding="utf-8")
    ws2_bm25.run_slice(slice_dir, True, tmp_path / "runs")
    theirs = run_utils.read_run(tmp_path / "runs" / f"nfcorpus-{len(DOCS)}-bm25s.trec")

    from publens.retrieval.engine import SearchEngine
    from publens.retrieval.index import build_index
    settings = make_settings(tmp_path, slice_dir)
    corpus = Corpus.load(slice_dir)
    build_index(corpus, settings, log=lambda m: None)
    engine = SearchEngine(corpus, settings).load()
    for qid, text in QUERIES.items():
        ws2_sorted = sorted(theirs[qid], key=lambda r: (-r["score"], r["doc_id"]))
        ours = engine.bm25_ranking(text, 1000)
        assert [r["doc_id"] for r in ws2_sorted] == [d for d, _ in ours]
        assert np.allclose([r["score"] for r in ws2_sorted], [s for _, s in ours], atol=1e-5)


# ------------------------------------------------------------------------------ metrics
def test_metrics_by_hand():
    qrels = {"a": 2, "b": 1, "c": 0}
    ranked = ["x", "a", "c", "b"]
    dcg = 2 / np.log2(3) + 1 / np.log2(5)
    idcg = 2 / np.log2(2) + 1 / np.log2(3)
    assert metrics.ndcg(ranked, qrels, 10) == pytest.approx(dcg / idcg)
    assert metrics.mrr(ranked, qrels, 10) == pytest.approx(0.5)
    assert metrics.recall(ranked, qrels, 2) == pytest.approx(0.5)
    assert metrics.precision(ranked, qrels, 4) == pytest.approx(0.5)
    assert metrics.first_relevant_rank(ranked, qrels) == 2
    run = metrics.evaluate_run({"q": ranked, "empty": []}, {"q": qrels, "empty": {"z": 0}})
    assert run["queries"] == 1 and run["MRR@10"] == pytest.approx(0.5)


def test_metrics_match_ranx_when_installed():
    ranx = pytest.importorskip("ranx")
    qrels = {"q1": {"a": 2, "b": 1}, "q2": {"c": 1}}
    run = {"q1": {"x": 0.9, "a": 0.8, "b": 0.1}, "q2": {"y": 0.5, "z": 0.4, "c": 0.3}}
    theirs = ranx.evaluate(ranx.Qrels.from_dict(qrels), ranx.Run.from_dict(run),
                           ["ndcg@10", "mrr@10", "recall@100"], make_comparable=True)
    ours = metrics.evaluate_run({q: sorted(r, key=r.get, reverse=True) for q, r in run.items()}, qrels)
    assert ours["nDCG@10"] == pytest.approx(theirs["ndcg@10"])
    assert ours["MRR@10"] == pytest.approx(theirs["mrr@10"])
    assert ours["Recall@100"] == pytest.approx(theirs["recall@100"])


# ------------------------------------------------------------------------------ engine
@pytest.fixture
def engine(tmp_path, fake_models):
    from publens.retrieval.engine import SearchEngine
    from publens.retrieval.index import build_index, index_status
    folder = write_corpus(tmp_path / "corpus")
    settings = make_settings(tmp_path, folder, rerank_depth=5, results=5)
    corpus = Corpus.load(folder)
    assert not index_status(corpus, settings)["ready"]
    build_index(corpus, settings, log=lambda m: None)
    assert index_status(corpus, settings)["ready"]
    eng = SearchEngine(corpus, settings).load()
    eng.warm_up()
    return eng


def test_engine_publens_mode_provenance(engine):
    res = engine.search("Does metformin lower colorectal cancer risk in diabetes?")
    assert [s["stage"] for s in res["stages"]] == ["bm25", "medcpt", "rrf", "rerank"]
    top = res["hits"][0]
    assert top["doc_id"] == "1001" and top["reranked"] and top["score_kind"] == "cross-encoder logit"
    assert set(top["ranks"]) == {"bm25", "medcpt", "rrf", "rerank"}
    assert top["gold"] == 2                                   # recognised as benchmark q1
    assert res["benchmark"]["qid"] == "q1" and res["benchmark"]["relevant"] == 2
    assert set(res["benchmark"]["scorecards"]) == {"bm25", "medcpt", "rrf", "final"}
    assert set(res["stage_top"]) == {"bm25", "medcpt", "rrf", "rerank"}
    assert len(res["hits"]) == 5


def test_engine_modes_filters_and_errors(engine):
    for mode, stages in (("bm25", ["bm25"]), ("medcpt", ["medcpt"]), ("hybrid", ["bm25", "medcpt", "rrf"])):
        res = engine.search("statins atrial fibrillation", mode=mode, k=3)
        assert [s["stage"] for s in res["stages"]] == stages
        assert all(not h["reranked"] for h in res["hits"])
    res = engine.search("cancer", year_min=2014, year_max=2016, k=10)
    assert res["hits"] and all(2014 <= h["year"] <= 2016 for h in res["hits"])
    assert res["params"]["filtered_documents"] == 3
    res = engine.search("cancer", k=8, rerank_depth=2)           # tail keeps fused order
    assert [h["reranked"] for h in res["hits"]][:3] == [True, True, False]
    assert engine.search("what is the")["hits"]                    # stopword-only query still answers
    with pytest.raises(ValueError):
        engine.search("   ")
    with pytest.raises(ValueError):
        engine.search("cancer", mode="nope")


def test_evaluation_writes_tables(engine, tmp_path):
    from publens.evaluation import evaluate
    rep = evaluate(engine, rerank_depth="all", out_dir=tmp_path / "eval", log=lambda m: None)
    assert set(rep["metrics"]) == {"BM25", "MedCPT", "RRF", "Cross-encoder"}
    assert rep["queries"] == 2 and 0 <= rep["metrics"]["Cross-encoder"]["nDCG@10"] <= 1
    assert "| Cross-encoder |" in rep["markdown"]
    assert (tmp_path / "eval" / "latest.json").exists()
    assert len(list((tmp_path / "eval").glob("*.trec"))) == 4


def test_index_rebuilds_only_when_corpus_changes(engine, tmp_path):
    from publens.retrieval.index import index_status
    folder = engine.corpus.path
    with open(folder / "documents.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"doc_id": "2000", "title": "New", "text": "new document"}) + "\n")
    changed = Corpus.load(folder)
    assert not index_status(changed, engine.settings)["ready"]


# ------------------------------------------------------------------------------ service + API
@pytest.fixture
def service(tmp_path, fake_models):
    from publens.service import PubLens
    folder = write_corpus(tmp_path / "svc")
    svc = PubLens(make_settings(tmp_path, folder, rerank_depth=5))
    svc.settings.overview.profile = "offline"
    svc.start()
    assert svc.state == "ready", svc.error
    return svc


def test_service_overview_offline_profile_with_events(service):
    res = service.search("Does metformin lower colorectal cancer risk in diabetes?")
    events = []
    ov = service.overview(res["query"], [h["doc_id"] for h in res["hits"]],
                          on_event=lambda stage, info: events.append(stage))
    assert events == ["generating", "draft", "verifying"]
    assert ov["sentences"] and ov["profile"] == "offline"
    assert set(ov["given_pmids"]) <= {h["doc_id"] for h in res["hits"]}


def test_featured_demo_questions(service):
    (service.corpus.path / "demo_questions.json").write_text(json.dumps([
        {"qid": "q2", "note": "statins"}, {"question": "A free-text demo question?"},
        {"qid": "missing-and-no-text"}]), encoding="utf-8")
    featured = service.examples()["featured"]
    assert [f["question"] for f in featured] == [QUERIES["q2"], "A free-text demo question?"]
    assert featured[0]["note"] == "statins" and featured[0]["relevant"] == 1


def test_alias_round_trip_for_non_pmid_ids():
    hits, back = alias_hits([{"pmid": "MED-10"}, {"pmid": "MED-11"}])
    assert [h["pmid"] for h in hits] == ["10000001", "10000002"]
    result = {"sentences": [{"pmids": ["10000002"], "verdicts": {"10000002": 1.0},
                             "details": {"10000002": {"pmid": "10000002"}}}], "given_pmids": ["10000001"]}
    out = unalias(result, back)
    assert out["sentences"][0]["pmids"] == ["MED-11"]
    assert out["sentences"][0]["details"] == {"MED-11": {"pmid": "MED-11"}}
    assert alias_hits([{"pmid": "123"}]) == ([{"pmid": "123"}], {})


def test_service_overview_with_non_numeric_ids(tmp_path, fake_models):
    from publens.service import PubLens
    docs = [{**d, "doc_id": f"MED-{d['doc_id']}"} for d in DOCS]
    folder = write_corpus(tmp_path / "nf", docs=docs, queries=None, qrels=None)
    svc = PubLens(make_settings(tmp_path, folder)).start()
    res = svc.search("metformin colorectal cancer diabetes")
    ov = svc.overview(res["query"], [h["doc_id"] for h in res["hits"]], profile="offline")
    cited = {p for s in ov["sentences"] for p in s["pmids"]}
    assert cited and all(p.startswith("MED-") for p in cited)


def test_api_endpoints(service):
    from fastapi.testclient import TestClient
    from publens.api import create_app
    client = TestClient(create_app(service))
    st = client.get("/api/status").json()
    assert st["state"] == "ready" and st["corpus"]["documents"] == len(DOCS)
    assert {p["name"] for p in st["profiles"]} >= {"tamu", "offline"}
    assert client.get("/").status_code == 200 and "PubLens" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    ex = client.get("/api/examples").json()
    assert {b["qid"] for b in ex["benchmark_all"]} == {"q1", "q2"}
    res = client.get("/api/search", params={"q": "statins atrial fibrillation surgery"}).json()
    assert res["hits"][0]["doc_id"] == "1002"
    assert client.get("/api/search", params={"q": "x", "mode": "bad"}).status_code == 400
    assert client.get("/api/doc/1001").json()["title"].startswith("Metformin")
    assert client.get("/api/doc/nope").status_code == 404
    ids = ",".join(h["doc_id"] for h in res["hits"])
    with client.stream("GET", "/api/overview/stream",
                       params={"q": res["query"], "ids": ids, "profile": "offline"}) as stream:
        events = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
    assert [e["type"] for e in events] == ["start", "generating", "draft", "verifying", "done"]
    assert events[-1]["result"]["sentences"]
    post = client.post("/api/overview", json={"question": res["query"], "doc_ids": ids.split(","),
                                              "profile": "offline"})
    assert post.status_code == 200 and post.json()["sentences"]
    bad = client.post("/api/overview", json={"question": "q", "doc_ids": ["1001"], "profile": "nope"})
    assert bad.status_code == 502
    assert set(client.get("/api/eval").json()) == {"corpus", "reference"}
    service.settings.app.pubmed_compare = False
    assert client.get("/api/pubmed", params={"q": "x"}).status_code == 404


def test_settings_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("PUBLENS_RERANK_DEPTH", "7")
    s = load_settings(overrides={"retrieval.results": 9})
    assert s.retrieval.rerank_depth == 7 and s.retrieval.results == 9
    assert s.profiles["offline"].config.endswith("offline_judge.toml")
    assert s.index_dir.name == s.corpus_path.name
    with pytest.raises(KeyError):
        load_settings(overrides={"retrieval.nope": 1}, use_env=False)
