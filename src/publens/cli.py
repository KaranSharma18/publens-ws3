"""PubLens command line:  uv run publens <command> [options]

    doctor        check Python, models, corpus, indexes and API keys
    models        download the three MedCPT models (once, ~1.3 GB)
    build-corpus  BioASQ questions -> corpus folder (abstracts fetched from PubMed)
    index         build or refresh the BM25 + MedCPT indexes of the corpus
    search        ranked results in the terminal
    ask           search + verified AI overview in the terminal
    eval          retrieval metrics per stage on the corpus's benchmark questions
    warmup        run demo questions once so the live demo answers instantly
    serve         start the web app

Common options: --corpus PATH (or PUBLENS_CORPUS), --settings FILE, --profile NAME,
--device cpu|cuda, --precision fp32|bf16, --rerank-depth N.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

from .settings import REPO_ROOT, load_settings


def _settings(args):
    overrides = {"corpus.path": getattr(args, "corpus", None),
                 "overview.profile": getattr(args, "profile", None),
                 "retrieval.device": getattr(args, "device", None),
                 "retrieval.precision": getattr(args, "precision", None),
                 "retrieval.rerank_depth": getattr(args, "rerank_depth", None),
                 "app.port": getattr(args, "port", None),
                 "app.host": getattr(args, "host", None),
                 "app.use_cache": getattr(args, "use_cache", None)}
    return load_settings(getattr(args, "settings", None), overrides)


def _service(args, start: bool = True):
    from .corpus import CorpusError
    from .service import PubLens
    try:
        service = PubLens(_settings(args))
    except CorpusError as exc:
        sys.exit(f"Corpus problem: {exc}")
    if start:
        service.start()
        if service.state != "ready":
            sys.exit(f"PubLens could not start: {service.error}")
    return service


_ASCII = str.maketrans({"→": "->", "·": "|", "…": "...", "–": "-", "—": "-", "✓": "OK", "✦": "*"})


def _ascii(text: str) -> str:
    """Terminal-safe text: Windows consoles and pipes may not render arrows or middle dots."""
    return str(text).translate(_ASCII)


def _short(text: str, n: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[: n - 3] + "..."


# ------------------------------------------------------------------------------- commands
def cmd_doctor(args):
    import platform
    from .corpus import Corpus, CorpusError
    from .retrieval.index import index_status
    from .retrieval.models import model_is_cached
    s = _settings(args)
    ok = lambda b: "OK  " if b else "!!  "   # noqa: E731
    print(f"PubLens doctor  (settings: {s.source or 'built-in defaults'})\n")
    print(f"{ok(sys.version_info >= (3, 11))}Python {platform.python_version()}")
    try:
        import torch
        print(f"OK  torch {torch.__version__}; CUDA available: {torch.cuda.is_available()}; "
              f"CPU threads: {os.cpu_count()}")
    except ImportError:
        print("!!  torch is not installed: run `uv sync`")
    r = s.retrieval
    for name in (r.query_model, r.article_model, r.cross_model):
        cached = model_is_cached(name)
        print(f"{ok(cached)}model {name}: {'downloaded' if cached else 'missing -> uv run publens models'}")
    try:
        corpus = Corpus.load(s.corpus_path)
        st = corpus.stats()
        print(f"OK  corpus {s.corpus_path}: {st['documents']} documents, {st['queries']} queries, "
              f"{st['benchmark_queries']} with gold labels, files {st['files']}")
        for w in st["warnings"]:
            print(f"    note: {w}")
        idx = index_status(corpus, s)
        print(f"{ok(idx['ready'])}indexes {idx['dir']}: BM25 {'ready' if idx['bm25'] else 'missing/stale'}, "
              f"MedCPT {'ready' if idx['dense'] else 'missing/stale'}"
              + ("" if idx["ready"] else "  -> uv run publens index"))
    except CorpusError as exc:
        print(f"!!  corpus: {exc}")
    from publens_ws3.config import load_dotenv
    load_dotenv(REPO_ROOT / ".env")
    for name, p in s.profiles.items():
        missing = [e for e in p.requires_env if not os.environ.get(e)]
        print(f"{ok(not missing)}overview profile '{name}': {_ascii(p.label)}"
              + (f"  (missing {', '.join(missing)} in .env)" if missing else ""))
    print(f"    default overview profile: {s.overview.profile}")
    print(f"    NCBI_API_KEY: {'set' if os.environ.get('NCBI_API_KEY') else 'not set (optional)'}")


def cmd_models(args):
    from .retrieval.models import local_model_path
    s = _settings(args)
    for name in (s.retrieval.query_model, s.retrieval.article_model, s.retrieval.cross_model):
        t = time.time()
        print(f"{name} -> {local_model_path(name)} ({time.time() - t:.0f}s)")


def cmd_build_corpus(args):
    from publens_ws3.config import load_dotenv
    from .build_corpus import build_bioasq_corpus
    load_dotenv(REPO_ROOT / ".env")
    build_bioasq_corpus(args.bioasq, args.out, question_files=args.questions,
                        n_questions=args.n_questions, background=args.background,
                        topics=args.topics, topic_docs=args.topic_docs, seed=args.seed,
                        cache_dir=REPO_ROOT / "cache" / "publens" / "pubmed", name=args.name)
    print(f"\nNext: uv run publens index --corpus {args.out}")


def cmd_index(args):
    from .corpus import Corpus, CorpusError
    from .retrieval.index import build_index
    s = _settings(args)
    try:
        corpus = Corpus.load(s.corpus_path)
    except CorpusError as exc:
        sys.exit(f"Corpus problem: {exc}")
    for w in corpus.warnings:
        print(f"note: {w}")
    status = build_index(corpus, s, rebuild=args.rebuild)
    print(f"\nindexes ready: {status['ready']} ({status['dir']})")


def _print_hits(result: dict) -> None:
    print(f"\n{_ascii(result['mode_label'])}  |  {result['documents']} documents  |  "
          f"{result['total_ms'] / 1000:.2f}s")
    for st in result["stages"]:
        extra = f", {st['cached']} cached" if "cached" in st else ""
        print(f"  {st['label']:<14} {st['ms']:>8.0f} ms  ({st['candidates']} candidates{extra})")
    bench = result.get("benchmark")
    print()
    print(f"{'#':>3}  {'PMID':<10} {'year':<5} {'BM25':>5} {'MedCPT':>6} {'RRF':>5} {'score':>8}  title")
    for h in result["hits"]:
        rk = h["ranks"]
        fmt = lambda v: "-" if v is None else str(v)  # noqa: E731
        gold = " *" if h.get("gold") else "  "
        print(f"{h['rank']:>3}{gold}{_short(h['doc_id'], 10):<10} {str(h.get('year', '')):<5} "
              f"{fmt(rk.get('bm25')):>5} {fmt(rk.get('medcpt')):>6} {fmt(rk.get('rrf')):>5} "
              f"{h['score']:>8.3f}  {_short(h['title'], 70)}")
    if bench:
        f = bench["scorecards"]["final"]
        print(f"\n* = BioASQ gold article. Gold in top 10: {f['found@10']} of {bench['relevant']}; "
              f"nDCG@10 {f['ndcg@10']:.3f}; first gold at rank {f['first_relevant']}")


def cmd_search(args):
    service = _service(args)
    result = service.search(args.query, mode=args.mode, k=args.k)
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        _print_hits(result)


def cmd_ask(args):
    from publens_ws3.overview import render_text
    service = _service(args)
    result = service.search(args.query, mode=args.mode, k=max(args.k, args.top_k or 8))
    _print_hits(result)
    ids = [h["doc_id"] for h in result["hits"]]
    print("\nWriting and verifying the AI overview...", flush=True)
    ov = service.overview(args.query, ids, args.profile, args.top_k,
                          on_event=lambda stage, info: print(f"  [{stage}]", flush=True))
    print()
    print(json.dumps(ov, indent=2, ensure_ascii=False) if args.json else _ascii(render_text(ov)))
    print(f"\n({_ascii(ov['profile_label'])}; {ov['elapsed_s']} s)")


def cmd_eval(args):
    from .evaluation import evaluate
    args.use_cache = True            # batch job: reuse cross-encoder scores between runs
    service = _service(args)
    depth = args.rerank_depth_eval
    depth = "all" if str(depth).lower() == "all" else int(depth)
    s = service.settings.retrieval
    out = REPO_ROOT / "results" / "retrieval" / service.corpus.name
    report = evaluate(service.engine, depth, args.first_stage_depth or s.first_stage_depth,
                      args.rrf_k or s.rrf_k, args.limit, out)
    print()
    print(report["markdown"])
    print(f"wrote {report['written_to']} (latest.json is shown on the app's Evaluation page)")


def _demo_questions(service, args) -> list[dict]:
    if args.questions:
        path = Path(args.questions)
        text = path.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
            items = data if isinstance(data, list) else [{"question": v} for v in data.values()]
            return [{"question": d["question"] if isinstance(d, dict) else str(d),
                     "qid": d.get("qid") if isinstance(d, dict) else None} for d in items]
        except json.JSONDecodeError:
            return [{"question": line.strip(), "qid": None} for line in text.splitlines() if line.strip()]
    ex = service.examples(n=args.n, seed=args.seed)
    picked = ex["featured"] or ex["benchmark"]          # the curated demo list when there is one
    return [{"question": b["question"], "qid": b.get("qid")} for b in picked] + \
        [{"question": p["question"], "qid": None} for p in ex["plain"][: args.plain]]


def cmd_warmup(args):
    args.use_cache = True            # warming up only makes sense with the cache on
    service = _service(args)
    questions = _demo_questions(service, args)
    print(f"Warming up {len(questions)} questions (search{'' if args.no_overview else ' + overview'})")
    failures = 0
    for i, q in enumerate(questions, 1):
        t = time.time()
        res = service.search(q["question"], qid=q.get("qid"))
        line = f"[{i}/{len(questions)}] search {time.time() - t:.1f}s"
        if not args.no_overview:
            t = time.time()
            try:
                # res["query"] is whitespace-normalised exactly as the web UI sends it, so the
                # cached LLM replies match what the browser will ask for.
                ov = service.overview(res["query"], [h["doc_id"] for h in res["hits"]], args.profile)
                rate = ov.get("support_rate")
                line += (f", overview {time.time() - t:.1f}s "
                         f"({'-' if rate is None else f'{rate:.0%}'} supported)")
            except Exception as exc:
                failures += 1
                line += f", overview FAILED: {exc}"
        print(f"{line}  {_short(q['question'], 70)}", flush=True)
    print("Done. These questions answer from cache when the app runs with use_cache = true "
          "(or `serve --use-cache`)." + (f" ({failures} overview failures)" if failures else ""))


def cmd_serve(args):
    import uvicorn
    from .api import create_app
    service = _service(args, start=False)
    s = service.settings
    service.start_in_background()
    app = create_app(service)
    url = f"http://{'127.0.0.1' if s.app.host in ('0.0.0.0', '') else s.app.host}:{s.app.port}"
    print(f"\n  PubLens is starting at {url}   (corpus: {service.corpus.name}, "
          f"{len(service.corpus)} documents; Ctrl+C to stop)\n", flush=True)
    if s.app.open_browser and not args.no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(app, host=s.app.host, port=s.app.port, log_level="warning")
    except OSError as exc:
        sys.exit(f"Could not start the server on port {s.app.port}: {exc}. "
                 f"Try: uv run publens serve --port {s.app.port + 1}")


# --------------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--corpus", help="corpus folder (default: [corpus].path in configs/publens.toml)")
    common.add_argument("--settings", help="settings TOML (default: configs/publens.toml)")
    common.add_argument("--device", help="cpu | cuda | auto")
    common.add_argument("--precision", choices=["fp32", "bf16"])
    common.add_argument("--rerank-depth", type=int, help="fused candidates re-scored by the cross-encoder")
    common.add_argument("--profile", help="overview profile: tamu | tamu_claude | gemini | offline")
    common.add_argument("--use-cache", action="store_true", default=None,
                        help="answer repeated questions from cache (default: everything runs live)")

    p = argparse.ArgumentParser(prog="publens", description="PubLens: hybrid biomedical search "
                                "with verified AI overviews")
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, fn, help_text):
        sp = sub.add_parser(name, parents=[common], help=help_text, description=help_text)
        sp.set_defaults(func=fn)
        return sp

    add("doctor", cmd_doctor, "check Python, models, corpus, indexes and API keys")
    add("models", cmd_models, "download the MedCPT models (once)")

    sp = add("build-corpus", cmd_build_corpus, "build a corpus folder from BioASQ questions + PubMed")
    sp.add_argument("--bioasq", required=True, help="BioASQ JSON (e.g. data/bioasq/raw/training14b.json)")
    sp.add_argument("--out", required=True, help="corpus folder to write, e.g. corpora/my_corpus")
    sp.add_argument("--questions", nargs="*", help="question files whose questions become the benchmark "
                    "queries (default: a seeded sample of --n-questions)")
    sp.add_argument("--n-questions", type=int, default=50)
    sp.add_argument("--background", type=int, default=3000, help="distractor articles to add")
    sp.add_argument("--topics", help="plain-language questions JSON (adds PubMed results for each)")
    sp.add_argument("--topic-docs", type=int, default=30)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--name", default="BioASQ corpus")

    sp = add("index", cmd_index, "build or refresh the BM25 + MedCPT indexes")
    sp.add_argument("--rebuild", action="store_true", help="rebuild even if up to date")

    for name, fn, help_text in (("search", cmd_search, "ranked results in the terminal"),
                                ("ask", cmd_ask, "search + verified AI overview in the terminal")):
        sp = add(name, fn, help_text)
        sp.add_argument("query")
        sp.add_argument("--mode", default="publens", choices=["publens", "hybrid", "medcpt", "bm25"])
        sp.add_argument("--k", type=int, default=10)
        sp.add_argument("--top-k", type=int, help="abstracts given to the LLM (default 8)")
        sp.add_argument("--json", action="store_true")

    sp = add("eval", cmd_eval, "per-stage retrieval metrics on the corpus's benchmark questions")
    sp.add_argument("--depth", dest="rerank_depth_eval", default="20",
                    help="cross-encoder depth: a number, or 'all' to re-score every fused "
                         "candidate as WS2 did (slow on CPU). Default 20 = the live app")
    sp.add_argument("--first-stage-depth", type=int)
    sp.add_argument("--rrf-k", type=int)
    sp.add_argument("--limit", type=int, help="only the first N questions")

    sp = add("warmup", cmd_warmup, "run demo questions once so the live demo is instant "
             "(default: the corpus's demo_questions.json, else a sample of benchmark questions)")
    sp.add_argument("--questions", help="JSON list or text file (one question per line)")
    sp.add_argument("--n", type=int, default=6, help="benchmark questions to sample when the "
                    "corpus has no demo_questions.json")
    sp.add_argument("--plain", type=int, default=3, help="plain-language examples to add (0 = none)")
    sp.add_argument("--seed", type=int, default=7)
    sp.add_argument("--no-overview", action="store_true", help="search only")

    sp = add("serve", cmd_serve, "start the web app")
    sp.add_argument("--port", type=int)
    sp.add_argument("--host")
    sp.add_argument("--no-browser", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):        # Windows consoles: never crash on symbols
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
