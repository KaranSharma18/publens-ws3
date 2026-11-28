import csv
import json

import pytest

from publens_ws3 import OverviewPipeline
from publens_ws3.eval import (binary_report, bootstrap_ci, build_snippet_pairs, cohen_kappa,
                              compute_metrics, export_audit, export_error_sheet, roc_auc,
                              run_selfcheck, run_snippet_test, score_audit, sweep)
from publens_ws3.eval.threshold import best_threshold


def test_cohen_kappa_textbook_example():
    a = [1, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    b = [1, 0, 0, 0, 1, 0, 1, 1, 1, 1]
    assert cohen_kappa(a, b) == pytest.approx(0.5833, abs=1e-3)
    assert cohen_kappa(["S", "S"], ["S", "S"]) == 1.0


def test_roc_auc_and_binary_report():
    assert roc_auc([0.9, 0.8, 0.7, 0.6], [True, True, False, False]) == 1.0
    assert roc_auc([0.9, 0.8, 0.7, 0.6], [True, False, True, False]) == 0.75
    r = binary_report([True, True, False, False], [True, False, True, False])
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["accuracy"] == 0.5


def test_bootstrap_ci_brackets_mean():
    ci = bootstrap_ci([0, 1] * 50, lambda s: sum(s) / len(s), n_boot=300, seed=1)
    assert ci[0] < 0.5 < ci[1]


def test_sweep_and_best_threshold():
    rows = sweep([0.9, 0.8, 0.3, 0.2], [True, True, False, False], [0.1, 0.5, 0.95])
    assert best_threshold(rows)["threshold"] == 0.5


@pytest.fixture
def run_results(make_cfg, sample_questions, sample_hits):
    cfg = make_cfg(**{"llm.extra_body": {"mock_inject": ["bad_pmid", "overclaim"]}})
    pipe = OverviewPipeline(cfg)
    return [pipe.run(q.question, sample_hits[q.id], qid=q.id).to_dict() for q in sample_questions]


def test_metrics(run_results, sample_questions):
    m = compute_metrics(run_results, {q.id: q for q in sample_questions}, n_boot=100)
    assert m["n_questions"] == 3 and m["abstention_rate"] == 0
    assert 0 < m["sentence_support_rate"] < 1
    assert m["dropped_citations"] == 3 and m["dropped_citation_rate"] == pytest.approx(3 / 16)
    assert m["gold_citation_rate"] == 1.0
    strict = compute_metrics(run_results, threshold=1.01, n_boot=0)
    assert strict["sentence_support_rate"] == 0


def test_audit_roundtrip(run_results, tmp_path):
    pop = export_audit(run_results, tmp_path, n=10, n_overlap=4, seed=1)
    assert pop["n_sampled"] == 10
    header = next(csv.reader(open(tmp_path / "annotator_A.csv", encoding="utf-8-sig")))
    assert "verifier_label" not in header and "verifier_entailment" not in header   # blind
    key = {r["pair_id"]: r for r in csv.DictReader(open(tmp_path / "audit_key.csv", encoding="utf-8-sig"))}
    for name in ("A", "B"):
        path = tmp_path / f"annotator_{name}.csv"
        rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        for r in rows:
            r["label"] = "S" if key[r["pair_id"]]["verifier_label"] == "entailed" else "N"
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    report = score_audit(tmp_path, n_boot=50)
    assert report["agreement"]["kappa_3class"] == 1.0
    assert report["strict"]["precision"] == 1.0 and report["strict"]["recall"] == 1.0
    overlap_ids = [k for k, r in key.items() if r["in_overlap"] == "True"]
    assert len(overlap_ids) == 4

    # Bake-off: re-score the same labeled pairs with a verifier (here the same lexical one,
    # so it must reproduce the original verdicts exactly).
    from publens_ws3.eval import rescore_audit
    verifier = OverviewPipeline(make_cfg_for_rescore(tmp_path), llm=object()).verifier
    re = rescore_audit(tmp_path, run_results, verifier)
    assert re["n_pairs"] == 10
    assert re["strict"]["precision"] == 1.0 and re["strict"]["recall"] == 1.0


def make_cfg_for_rescore(tmp_path):
    from publens_ws3.config import load_config
    return load_config(overrides={"llm.provider": "mock", "verifier.scorer": "lexical",
                                  "llm.cache_dir": str(tmp_path / "llm"),
                                  "verifier.cache_dir": str(tmp_path / "nli")}, use_env=False)


def test_snippet_test_with_lexical(make_cfg, sample_questions, store):
    pairs, hits = build_snippet_pairs(sample_questions, store, n_pos=20, seed=0)
    kinds = {p["kind"] for p in pairs}
    assert kinds == {"verbatim", "other_question"}
    verifier = OverviewPipeline(make_cfg(), llm=object()).verifier
    report = run_snippet_test(pairs, hits, verifier)
    assert report["by_kind"]["verbatim"]["accuracy"] == 1.0
    assert report["roc_auc"] > 0.8


def test_selfcheck_runs(make_cfg):
    verifier = OverviewPipeline(make_cfg(), llm=object()).verifier
    report = run_selfcheck(verifier)
    assert report["total"] == 10
    # word overlap cannot see reversed direction or wrong numbers
    wrong = {r["case"] for r in report["rows"] if not r["correct"]}
    assert {"reversed direction", "wrong number"} <= wrong


def test_error_sheet(run_results, tmp_path):
    n = export_error_sheet(run_results, tmp_path / "errors.csv")
    assert n == 3
    rows = list(csv.DictReader(open(tmp_path / "errors.csv", encoding="utf-8-sig")))
    assert all("cures every patient" in r["sentence"] for r in rows)
    json.dumps(rows)
