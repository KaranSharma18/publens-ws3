"""The full WS3 workflow through the CLI, offline (mock LLM + word-overlap scorer)."""
import json

from publens_ws3.cli import main

from .conftest import SAMPLE


def test_cli_workflow(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    offline = ["--set", "llm.provider=mock", "--set", "verifier.scorer=lexical",
               "--set", 'llm.extra_body={"mock_inject": ["bad_pmid", "overclaim"]}']
    bioasq = str(SAMPLE / "bioasq_sample.json")
    abstracts = str(SAMPLE / "abstracts.json")

    main(["prepare-bioasq", "--bioasq", bioasq, "--out", "data/bioasq",
          "--n-dev", "1", "--n-test", "2", "--n-ws3", "2"])
    main(["build-hits", "--questions", bioasq, "--source", "gold", "--abstracts", abstracts,
          "--out", "hits/gold.json"])
    main(["run", "--questions", bioasq, "--hits", "hits/gold.json", "--out", "results/r.jsonl",
          "--fresh", *offline])
    lines = (tmp_path / "results/r.jsonl").read_text().splitlines()
    assert len(lines) == 3

    # resuming skips finished questions
    main(["run", "--questions", bioasq, "--hits", "hits/gold.json", "--out", "results/r.jsonl", *offline])
    assert len((tmp_path / "results/r.jsonl").read_text().splitlines()) == 3

    main(["metrics", "--results", "results/r.jsonl", "--questions", bioasq, "--out", "results/m"])
    m = json.loads((tmp_path / "results/m.json").read_text())
    assert m["n_questions"] == 3 and m["dropped_citations"] == 3

    main(["metrics", "--results", "results/r.jsonl", "--questions", bioasq, "--by-type"])
    assert "By question type" in capsys.readouterr().out
    main(["sweep", "--results", "results/r.jsonl"])
    main(["compare", "--results", "results/r.jsonl", "results/r.jsonl", "--names", "a", "b"])
    main(["show", "--results", "results/r.jsonl", "--qid", "syn-q2"])
    main(["audit-export", "--results", "results/r.jsonl", "--out", "audit", "--n", "8", "--overlap", "3"])
    assert (tmp_path / "audit/annotator_A.csv").exists()
    main(["audit-rescore", "--audit-dir", "audit", "--results", "results/r.jsonl", *offline])
    main(["errors", "--results", "results/r.jsonl", "--out", "results/errors.csv"])
    main(["selfcheck", *offline])
    main(["snippet-test", "--questions", bioasq, "--abstracts", abstracts, "--perturb", *offline])
    main(["ask", "--question", "Do statins reduce postoperative atrial fibrillation?",
          "--hits", "hits/gold.json", "--qid", "syn-q2", *offline])
    out = capsys.readouterr().out
    assert "Verifier self-check" in out and "Q: Do statins" in out
    main(["--set", "verifier.threshold=0.7", "config-show"])   # global --set before command
    assert '"threshold": 0.7' in capsys.readouterr().out
