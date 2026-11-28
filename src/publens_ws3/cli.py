"""Command-line interface:  uv run ws3 <command> [options]

Run `uv run ws3 --help` or `uv run ws3 <command> --help` for details. Every command accepts
--config PATH and --set section.key=value (repeatable) to change settings.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .config import load_config


# ---------------------------------------------------------------------------- helpers
def _cfg(args):
    return load_config(args.config, args.set)


def _store(args, cfg):
    from .data import JsonAbstractStore, PubMedClient
    if getattr(args, "abstracts", None):
        return JsonAbstractStore(args.abstracts)
    return PubMedClient.from_config(cfg.pubmed)


def _write(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"wrote {path}")


def _questions_index(path: str | None) -> dict | None:
    if not path:
        return None
    from .data import load_questions
    return {q.id: q for q in load_questions(path)}


# ---------------------------------------------------------------------------- commands
def cmd_config_show(args):
    print(json.dumps(_cfg(args).to_dict(), indent=2))


def cmd_llm_ping(args):
    from .llm import get_llm
    cfg = _cfg(args)
    llm = get_llm(cfg, use_cache=False)
    start = time.perf_counter()
    resp = llm.complete([{"role": "user", "content": args.prompt}])
    print(f"model: {resp.model}\nlatency: {time.perf_counter() - start:.2f}s\nusage: {resp.usage}")
    print(f"reply: {resp.text.strip()[:500]}")


def cmd_llm_models(args):
    from .llm import get_llm
    llm = get_llm(_cfg(args), use_cache=False)
    if not hasattr(llm, "list_models"):
        print("This provider cannot list models.")
        return
    for m in llm.list_models():
        print(m)


def cmd_prepare_bioasq(args):
    from .data import prepare_bioasq
    manifest = prepare_bioasq(args.bioasq, args.out, args.seed, args.n_dev, args.n_test,
                              args.n_ws3, args.split_file)
    print(json.dumps({k: v for k, v in manifest.items() if not k.endswith("_ids")}, indent=2))
    print(f"wrote {args.out}/dev.json, test.json, ws3_test{args.n_ws3}.json, split_manifest.json")


def cmd_build_hits(args):
    from .data import (GoldHits, PubMedKeywordHits, SearchFnHits, TrecRunHits, build_hits,
                       load_questions)
    cfg = _cfg(args)
    records = load_questions(args.questions)[: args.limit] if args.limit else load_questions(args.questions)
    k = args.k or cfg.generation.top_k
    if args.source == "gold":
        provider = GoldHits(_store(args, cfg), k)
    elif args.source == "pubmed":
        provider = PubMedKeywordHits(_store(args, cfg), k)
    elif args.source == "trec":
        if not (args.run and args.corpus):
            sys.exit("--source trec needs --run RUN_FILE and --corpus corpus.jsonl")
        provider = TrecRunHits(args.run, args.corpus, k)
    elif args.source == "search":
        if not args.search_fn:
            sys.exit("--source search needs --search-fn package.module:function")
        provider = SearchFnHits(args.search_fn, k)
    else:
        sys.exit(f"unknown source {args.source}")
    result = build_hits(records, provider, args.out)
    empty = [q for q, v in result.items() if not v["hits"]]
    print(f"wrote {args.out} ({len(result)} questions, {len(empty)} with no hits)")


def cmd_run(args):
    from .data import load_hits, load_questions
    from .overview import OverviewPipeline
    cfg = _cfg(args)
    records = load_questions(args.questions)
    if args.limit:
        records = records[: args.limit]
    hits = load_hits(args.hits)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists() and not args.fresh:
        with open(out, encoding="utf-8") as fh:
            done = {json.loads(line).get("qid") for line in fh if line.strip()}
        if done:
            print(f"resuming: {len(done)} questions already in {out} (use --fresh to restart)")
    elif args.fresh and out.exists():
        out.unlink()
    pipeline = OverviewPipeline(cfg)
    supported = total = 0
    with open(out, "a", encoding="utf-8") as fh:
        for i, rec in enumerate(records, 1):
            if rec.id in done:
                continue
            q_hits = hits.get(rec.id)
            if q_hits is None:
                print(f"[{i}/{len(records)}] {rec.id}: no hits entry, skipped")
                continue
            try:
                result = pipeline.run(rec.question, q_hits, qid=rec.id).to_dict()
            except Exception as exc:   # keep going; the error is recorded
                result = {"qid": rec.id, "question": rec.question, "answerable": False,
                          "sentences": [], "dropped_pmids": [], "given_pmids": [],
                          "evidence": [], "support_rate": None,
                          "meta": {"error": f"{type(exc).__name__}: {exc}"}}
                print(f"[{i}/{len(records)}] {rec.id}: ERROR {exc}")
            fh.write(json.dumps(result, ensure_ascii=False) + "\n")
            fh.flush()
            scored = [s for s in result["sentences"] if s.get("support_mode") != "abstention"]
            supported += sum(s["supported"] for s in scored)
            total += len(scored)
            rate = result.get("support_rate")
            print(f"[{i}/{len(records)}] {rec.id}: {len(result['sentences'])} sentences, "
                  f"supported {'-' if rate is None else f'{rate:.0%}'}, "
                  f"dropped {len(result['dropped_pmids'])}", flush=True)
    if total:
        print(f"done. supported sentences this session: {supported}/{total} = {supported / total:.1%}")
    print(f"results: {out}")
    print(f"see them: uv run ws3 report --results {out} --questions {args.questions}")


def cmd_ask(args):
    from .overview import OverviewPipeline, render_text
    cfg = _cfg(args)
    if args.hits:
        from .data import load_hits
        hits = load_hits(args.hits).get(args.qid, [])
    elif args.pmids:
        hits = _store(args, cfg).get_hits([p.strip() for p in args.pmids.split(",")])
    else:
        from .text_utils import question_to_keywords
        store = _store(args, cfg)
        term = args.keywords or question_to_keywords(args.question)
        hits = store.get_hits(store.esearch(term, retmax=20))
        print(f"(PubMed keyword search: '{term}' -> {len(hits)} abstracts)")
    result = OverviewPipeline(cfg).run(args.question, hits).to_dict()
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else render_text(result))


def cmd_show(args):
    from .eval import load_results
    from .overview import render_text
    results = load_results(args.results)
    chosen = [r for r in results if r.get("qid") == args.qid] if args.qid else results[args.index:args.index + 1]
    for r in chosen:
        print(render_text(r))
        print()


def cmd_report(args):
    from .eval import load_results
    from .report import build_report
    results = load_results(args.results)
    out = args.out or str(Path(args.results).with_suffix("")) + "_report.html"
    _write(out, build_report(results, _questions_index(args.questions), args.title or ""))
    print(f"open it in a browser: {Path(out).resolve()}")


def cmd_grade(args):
    from .eval import grade_results, grade_summary, grade_summary_markdown, load_results
    from .eval.grade import write_jsonl
    from .llm import get_llm
    cfg = _cfg(args)
    questions = _questions_index(args.questions)
    results = load_results(args.results)
    if args.limit:
        results = results[: args.limit]
    graded = grade_results(results, questions, get_llm(cfg.grader), cfg.grader.max_workers)
    out = args.out or str(Path(args.results).with_suffix("")) + "_graded.jsonl"
    write_jsonl(graded, out)
    print(f"wrote {out}")
    summary = grade_summary(graded, questions)
    md = grade_summary_markdown(summary)
    print(md)
    stem = str(Path(out).with_suffix(""))
    _write(stem + "_summary.md", md)
    _write(stem + "_summary.json", json.dumps(summary, indent=2))
    print(f"see them: uv run ws3 report --results {out} --questions {args.questions}")


def cmd_metrics(args):
    from .eval import compare_runs, compute_metrics, load_results, metrics_to_markdown
    results = load_results(args.results)
    questions = _questions_index(args.questions)
    m = compute_metrics(results, questions, threshold=args.threshold)
    md = metrics_to_markdown(m)
    if args.by_type:
        if not questions:
            sys.exit("--by-type needs --questions (the question types live there)")
        groups: dict[str, list] = {}
        for r in results:
            q = questions.get(str(r.get("qid")))
            groups.setdefault(q.type if q and q.type else "unknown", []).append(r)
        md += "\n\n### By question type\n\n" + compare_runs(
            {f"{t} (n={len(rs)})": rs for t, rs in sorted(groups.items())}, questions)
    print(md)
    if args.out:
        _write(f"{args.out}.json", json.dumps(m, indent=2))
        _write(f"{args.out}.md", md)


def cmd_compare(args):
    from .eval import compare_runs, load_results
    names = args.names or [Path(p).stem for p in args.results]
    if len(names) != len(args.results):
        sys.exit("--names must match --results in length")
    table = compare_runs({n: load_results(p) for n, p in zip(names, args.results)},
                         _questions_index(args.questions))
    print(table)
    if args.out:
        _write(args.out, table)


def cmd_sweep(args):
    from .eval import compute_metrics, load_results
    results = load_results(args.results)
    lines = ["| threshold | sentences supported | citation precision |", "|---|---|---|"]
    for t in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        m = compute_metrics(results, threshold=t, n_boot=0)
        f = lambda v: "-" if v is None else f"{100 * v:.1f}%"  # noqa: E731
        lines.append(f"| {t:.1f} | {f(m['sentence_support_rate'])} | {f(m['citation_precision'])} |")
    table = "\n".join(lines)
    print(table)
    if args.out:
        _write(args.out, table)


def cmd_audit_export(args):
    from .eval import export_audit, load_results
    pop = export_audit(load_results(args.results), args.out, args.n, args.overlap, args.seed)
    print(json.dumps(pop, indent=2))
    print("Give annotator_A.csv / annotator_B.csv + AUDIT_GUIDELINES.md to the annotators. "
          "Keep audit_key.csv to yourself.")


def cmd_audit_score(args):
    from .eval import audit_to_markdown, score_audit
    report = score_audit(args.audit_dir)
    md = audit_to_markdown(report)
    print(md)
    out = Path(args.audit_dir)
    _write(out / "audit_report.json", json.dumps(report, indent=2))
    _write(out / "audit_report.md", md)


def cmd_audit_rescore(args):
    from .eval import load_results, rescore_audit
    from .overview import OverviewPipeline
    cfg = _cfg(args)
    verifier = OverviewPipeline(cfg, llm=object()).verifier
    report = rescore_audit(args.audit_dir, load_results(args.results), verifier)
    s, l = report["strict"], report["lenient"]

    def f(v):
        return "-" if v is None else f"{v:.3f}"
    line = (f"| {report['scorer']} | {report['threshold']} | {report['n_pairs']} | "
            f"{f(s['precision'])} | {f(s['recall'])} | {f(s['f1'])} | {f(s['roc_auc'])} | "
            f"{f(l['precision'])} | {f(l['recall'])} |")
    print("| Verifier | Threshold | Pairs | Precision (strict) | Recall (strict) | F1 (strict) | "
          "ROC AUC | Precision (lenient) | Recall (lenient) |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(line)
    if args.out:
        _write(args.out, json.dumps(report, indent=2))


def cmd_snippet_test(args):
    from .data import load_questions
    from .eval import build_snippet_pairs, run_snippet_test, snippet_report_markdown
    from .llm import get_llm
    from .overview import OverviewPipeline
    cfg = _cfg(args)
    records = load_questions(args.questions)
    perturb = get_llm(cfg) if args.perturb else None
    pairs, hits = build_snippet_pairs(records, _store(args, cfg), args.n, args.seed, perturb)
    if not pairs:
        sys.exit("No usable snippet pairs (are abstracts available for the snippet PMIDs?)")
    verifier = OverviewPipeline(cfg, llm=perturb or object()).verifier
    report = run_snippet_test(pairs, hits, verifier)
    md = snippet_report_markdown(report)
    print(md)
    if args.out:
        _write(f"{args.out}.json", json.dumps({**report, "pairs": pairs}, indent=2))
        _write(f"{args.out}.md", md)


def cmd_selfcheck(args):
    from .eval import run_selfcheck, selfcheck_markdown
    from .overview import OverviewPipeline
    cfg = _cfg(args)
    verifier = OverviewPipeline(cfg, llm=object()).verifier
    report = run_selfcheck(verifier)
    print(selfcheck_markdown(report))
    if args.out:
        _write(args.out, selfcheck_markdown(report))


def cmd_errors(args):
    from .eval import export_error_sheet, load_results
    n = export_error_sheet(load_results(args.results), args.out, args.n, args.seed)
    print(f"wrote {args.out} ({n} unsupported sentences). Fill the 'category' column.")


# ---------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    # --config/--set work both before and after the command name.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", help="TOML config file (default: configs/default.toml)")
    common.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a config value, e.g. --set verifier.threshold=0.6")
    top = argparse.ArgumentParser(add_help=False)
    top.add_argument("--config", dest="config_global", help=argparse.SUPPRESS)
    top.add_argument("--set", dest="set_global", action="append", default=[],
                     help=argparse.SUPPRESS)

    p = argparse.ArgumentParser(prog="ws3", description="PubLens WS3: cited overviews + verification",
                                parents=[top])
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_text):
        sp = sub.add_parser(name, parents=[common], help=help_text, description=help_text)
        sp.set_defaults(func=fn)
        return sp

    add("config-show", cmd_config_show, "print the effective configuration")
    sp = add("llm-ping", cmd_llm_ping, "send one tiny prompt to the LLM to test the connection")
    sp.add_argument("--prompt", default="Reply with the single word OK.")
    add("llm-models", cmd_llm_models, "list model ids available to your API key")

    sp = add("prepare-bioasq", cmd_prepare_bioasq, "split a BioASQ training file into dev/test sets")
    sp.add_argument("--bioasq", required=True, help="e.g. training14b.json")
    sp.add_argument("--out", default="data/bioasq")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--n-dev", type=int, default=50)
    sp.add_argument("--n-test", type=int, default=350)
    sp.add_argument("--n-ws3", type=int, default=50, help="size of the WS3 test subset")
    sp.add_argument("--split-file", help="WS1's split (JSON {dev:[ids],test:[ids]} or TSV qid/split)")

    sp = add("build-hits", cmd_build_hits, "collect the abstracts each question will be answered from")
    sp.add_argument("--questions", required=True)
    sp.add_argument("--source", required=True, choices=["gold", "pubmed", "trec", "search"])
    sp.add_argument("--out", required=True)
    sp.add_argument("--k", type=int, help="abstracts per question (default generation.top_k)")
    sp.add_argument("--run", help="TREC run file from WS2 (source=trec)")
    sp.add_argument("--corpus", help="corpus.jsonl from WS1 (source=trec)")
    sp.add_argument("--search-fn", help="WS2 search function, e.g. retrieval.search:search")
    sp.add_argument("--abstracts", help="offline JSON abstract store instead of PubMed")
    sp.add_argument("--limit", type=int)

    sp = add("run", cmd_run, "generate + verify overviews for many questions (resumable)")
    sp.add_argument("--questions", required=True)
    sp.add_argument("--hits", required=True)
    sp.add_argument("--out", required=True, help="results JSONL")
    sp.add_argument("--limit", type=int)
    sp.add_argument("--fresh", action="store_true", help="overwrite instead of resuming")

    sp = add("ask", cmd_ask, "answer one question and print the verified overview")
    sp.add_argument("--question", required=True)
    sp.add_argument("--hits", help="hits JSON from build-hits (with --qid)")
    sp.add_argument("--qid")
    sp.add_argument("--pmids", help="comma-separated PMIDs to use as evidence")
    sp.add_argument("--keywords", help="PubMed keyword query to fetch evidence")
    sp.add_argument("--abstracts", help="offline JSON abstract store")
    sp.add_argument("--json", action="store_true", help="print the full JSON result")

    sp = add("show", cmd_show, "pretty-print results from a run")
    sp.add_argument("--results", required=True)
    sp.add_argument("--qid")
    sp.add_argument("--index", type=int, default=0)

    sp = add("report", cmd_report, "write an HTML page with every question, abstract, sentence and verdict")
    sp.add_argument("--results", required=True)
    sp.add_argument("--questions", help="questions file, to show reference answers and gold PMIDs")
    sp.add_argument("--out", help="default: <results>_report.html")
    sp.add_argument("--title")

    sp = add("grade", cmd_grade, "compare overviews with BioASQ expert answers + BioASQ metrics (uses [grader])")
    sp.add_argument("--results", required=True)
    sp.add_argument("--questions", required=True, help="BioASQ questions file with ideal answers")
    sp.add_argument("--out", help="default: <results>_graded.jsonl")
    sp.add_argument("--limit", type=int)

    sp = add("metrics", cmd_metrics, "faithfulness metrics for a run (report Table 4)")
    sp.add_argument("--results", required=True)
    sp.add_argument("--questions", help="question file with gold PMIDs (adds evidence-relevance metrics)")
    sp.add_argument("--threshold", type=float, help="re-label at a different threshold")
    sp.add_argument("--by-type", action="store_true", help="also break metrics down by question type")
    sp.add_argument("--out", help="output prefix, writes .json and .md")

    sp = add("compare", cmd_compare, "side-by-side metrics for several runs (experiments)")
    sp.add_argument("--results", nargs="+", required=True)
    sp.add_argument("--names", nargs="+")
    sp.add_argument("--questions")
    sp.add_argument("--out")

    sp = add("sweep", cmd_sweep, "how the headline numbers move with the threshold")
    sp.add_argument("--results", required=True)
    sp.add_argument("--out")

    sp = add("audit-export", cmd_audit_export, "write blind annotation sheets for the human audit")
    sp.add_argument("--results", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--n", type=int, default=150)
    sp.add_argument("--overlap", type=int, default=50)
    sp.add_argument("--seed", type=int, default=42)

    sp = add("audit-score", cmd_audit_score, "score filled audit sheets (kappa, precision, recall)")
    sp.add_argument("--audit-dir", required=True)

    sp = add("audit-rescore", cmd_audit_rescore,
             "score the audited pairs with another verifier (bake-off on the same human labels)")
    sp.add_argument("--audit-dir", required=True)
    sp.add_argument("--results", required=True, help="the run the audit was exported from")
    sp.add_argument("--out", help="JSON report path")

    sp = add("snippet-test", cmd_snippet_test, "verifier sanity test from BioASQ snippets (use dev)")
    sp.add_argument("--questions", required=True)
    sp.add_argument("--n", type=int, default=100, help="number of positive pairs")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--perturb", action="store_true",
                    help="also ask the LLM for paraphrases and contradictions (harder pairs)")
    sp.add_argument("--abstracts", help="offline JSON abstract store")
    sp.add_argument("--out", help="output prefix")

    sp = add("selfcheck", cmd_selfcheck, "10 hand-made pairs every verifier should get right")
    sp.add_argument("--out")

    sp = add("errors", cmd_errors, "error-analysis sheet of unsupported sentences")
    sp.add_argument("--results", required=True)
    sp.add_argument("--out", required=True)
    sp.add_argument("--n", type=int)
    sp.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):    # never crash on odd characters (Windows consoles)
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    args.config = args.config or getattr(args, "config_global", None)
    args.set = list(getattr(args, "set_global", []) or []) + list(args.set or [])
    args.func(args)


if __name__ == "__main__":
    main()
