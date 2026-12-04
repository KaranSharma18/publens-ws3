"""PubLens as a service: one corpus, the search engine and the AI-overview profiles.

The web API and the CLI both go through this class, so they behave the same.

    search(question)            -> ranked abstracts with per-stage provenance (WS2 pipeline)
    overview(question, doc_ids) -> cited overview, every sentence checked by the judge (WS3)
"""
from __future__ import annotations

import json
import os
import random
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import quote_plus

from .corpus import Corpus, normalize_query
from .retrieval.engine import MODES, SearchEngine
from .retrieval.index import build_index, index_status
from .settings import Profile, Settings


# ------------------------------------------------------------------------- id aliasing
def alias_hits(hits: list[dict]) -> tuple[list[dict], dict[str, str]]:
    """WS3 cites abstracts by numeric PMID. Corpora whose ids are not PMIDs (NFCorpus uses
    'MED-10') get temporary numeric aliases for the LLM; `unalias` maps them back."""
    if all(h["pmid"].isdigit() and len(h["pmid"]) <= 9 for h in hits):
        return hits, {}
    back = {}
    out = []
    for i, h in enumerate(hits):
        alias = str(10_000_001 + i)
        back[alias] = h["pmid"]
        out.append({**h, "pmid": alias})
    return out, back


def unalias(obj, back: dict[str, str]):
    if not back:
        return obj
    if isinstance(obj, dict):
        return {back.get(k, k): unalias(v, back) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unalias(v, back) for v in obj]
    if isinstance(obj, str) and obj in back:
        return back[obj]
    return obj


# ---------------------------------------------------------------- BioASQ expert answers
class BioasqReference:
    """Looks up BioASQ expert answers by question id or text, from the BioASQ training file.
    Used when a corpus has no questions.json of its own (for example a teammate's slice)."""

    def __init__(self, source: Path, cache_path: Path):
        self.source, self.cache_path = source, cache_path
        self.by_id: dict[str, dict] = {}
        self.by_text: dict[str, str] = {}
        self.loaded = False

    def load(self) -> None:
        if self.loaded or not self.source.exists():
            return
        stamp = f"{self.source.stat().st_size}-{int(self.source.stat().st_mtime)}"
        data = None
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if data.get("stamp") != stamp:
                    data = None
            except (OSError, json.JSONDecodeError):
                data = None
        if data is None:
            raw = json.loads(self.source.read_text(encoding="utf-8"))
            qs = raw.get("questions", raw) if isinstance(raw, dict) else raw
            entries = {}
            for q in qs:
                ideal = q.get("ideal_answer")
                entries[str(q.get("id"))] = {
                    "question": q.get("body", ""), "type": q.get("type", ""),
                    "ideal_answer": ideal[0] if isinstance(ideal, list) and ideal else ideal,
                    "exact_answer": q.get("exact_answer")}
            data = {"stamp": stamp, "entries": entries}
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        self.by_id = data["entries"]
        self.by_text = {normalize_query(v["question"]): k for k, v in self.by_id.items()}
        self.loaded = True

    def find(self, qid: str | None, text: str) -> dict | None:
        self.load()
        if qid and qid in self.by_id:
            return {"qid": qid, **self.by_id[qid]}
        key = self.by_text.get(normalize_query(text))
        return {"qid": key, **self.by_id[key]} if key else None


# ------------------------------------------------------------------------------ service
class PubLens:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.corpus = Corpus.load(settings.corpus_path)
        self.engine = SearchEngine(self.corpus, settings)
        self.state = "starting"
        self.message = "Starting"
        self.error: str | None = None
        self.log_lines: list[str] = []
        self._pipelines: dict[tuple, object] = {}
        self._pipeline_lock = threading.Lock()
        self.reference = BioasqReference(settings.resolve(settings.app.bioasq_reference),
                                         settings.cache_dir / "bioasq_reference.json")
        self._pubmed = None

    # -- lifecycle --------------------------------------------------------------------------
    def log(self, message: str) -> None:
        print(message, flush=True)
        self.message = message.strip()
        self.log_lines = (self.log_lines + [time.strftime("%H:%M:%S ") + message.strip()])[-50:]

    def start(self, build_if_missing: bool = True) -> "PubLens":
        try:
            status = index_status(self.corpus, self.settings)
            if not status["ready"]:
                if not build_if_missing:
                    raise RuntimeError("Indexes are missing or stale. Run: uv run publens index")
                self.state = "indexing"
                self.log(f"Building indexes for '{self.corpus.name}' ({len(self.corpus)} documents)")
                build_index(self.corpus, self.settings, log=self.log)
            self.state = "loading"
            self.log("Loading indexes and models")
            self.engine.load()
            self.engine.warm_up()
            self.state = "ready"
            self.log(f"Ready: {len(self.corpus)} documents, models on {self.engine.device} "
                     f"({self.engine.threads} threads)")
        except Exception as exc:
            self.state = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            self.log("Startup failed: " + self.error)
            traceback.print_exc()
        return self

    def start_in_background(self) -> threading.Thread:
        thread = threading.Thread(target=self.start, name="publens-start", daemon=True)
        thread.start()
        threading.Thread(target=self._load_reference, daemon=True).start()
        return thread

    def _load_reference(self) -> None:
        try:
            if not self.corpus.questions:
                self.reference.load()
        except Exception as exc:  # optional feature
            print(f"[publens] BioASQ reference not loaded: {exc}")

    # -- status -------------------------------------------------------------------------------
    def profile_status(self, profile: Profile) -> dict:
        missing = [e for e in profile.requires_env if not os.environ.get(e)]
        return {"name": profile.name, "label": profile.label, "description": profile.description,
                "available": not missing,
                "reason": f"set {', '.join(missing)} in .env" if missing else ""}

    def status(self) -> dict:
        r = self.settings.retrieval
        return {
            "state": self.state, "message": self.message, "error": self.error,
            "log": self.log_lines[-12:],
            "corpus": self.corpus.stats(),
            "index": index_status(self.corpus, self.settings),
            "device": str(self.engine.device), "threads": self.engine.threads,
            "precision": r.precision,
            "models": {"query": r.query_model, "article": r.article_model, "cross": r.cross_model},
            "retrieval": {"first_stage_depth": r.first_stage_depth, "rrf_k": r.rrf_k,
                          "rerank_depth": r.rerank_depth, "results": r.results},
            "modes": {k: v["label"] for k, v in MODES.items()},
            "overview": {"enabled": self.settings.overview.enabled,
                         "profile": self.settings.overview.profile,
                         "top_k": self.settings.overview.top_k},
            "profiles": [self.profile_status(p) for p in self.settings.profiles.values()],
            "pubmed_compare": self.settings.app.pubmed_compare,
        }

    # -- examples -----------------------------------------------------------------------------
    def examples(self, n: int = 8, seed: int | None = None) -> dict:
        bench = []
        for qid in self.corpus.benchmark_qids:
            extras = self.corpus.questions.get(qid, {})
            bench.append({"qid": qid, "question": self.corpus.queries[qid],
                          "type": extras.get("type", ""),
                          "relevant": len(self.corpus.relevant(qid))})
        # Optional curated list for the live demo: corpora/<name>/demo_questions.json
        # [{"question": "...", "qid": "...", "note": "why it is a good demo"}, ...]
        featured = []
        demo_file = self.corpus.path / "demo_questions.json"
        if demo_file.exists():
            try:
                by_qid = {b["qid"]: b for b in bench}
                for item in json.loads(demo_file.read_text(encoding="utf-8")):
                    qid = item.get("qid")
                    base = by_qid.get(qid, {"qid": qid, "question": item.get("question"), "type": ""})
                    if base.get("question"):
                        featured.append({**base, "note": item.get("note", "")})
            except (OSError, json.JSONDecodeError, AttributeError):
                featured = []
        shown = {f["qid"] for f in featured}
        pool = [b for b in bench if b["qid"] not in shown]        # no repeats of featured ones
        # Optional fixed benchmark list: corpora/<name>/benchmark_questions.json
        # [{"qid": "...", "question": "..."}, ...]; without it, a random sample of n.
        fixed = None
        fixed_file = self.corpus.path / "benchmark_questions.json"
        if fixed_file.exists():
            try:
                by_qid = {b["qid"]: b for b in pool}
                fixed = [by_qid[item["qid"]] for item in json.loads(fixed_file.read_text(encoding="utf-8"))
                         if item.get("qid") in by_qid]
            except (OSError, json.JSONDecodeError, AttributeError, TypeError):
                fixed = None
        if fixed:
            sample = fixed
        else:
            sample = random.Random(seed).sample(pool, min(n, len(pool))) if pool else []
        plain = []
        path = self.settings.resolve(self.settings.app.examples_file)
        if path.exists():
            try:
                plain = [{"question": q.get("question"), "qid": None}
                         for q in json.loads(path.read_text(encoding="utf-8")) if q.get("question")]
            except (OSError, json.JSONDecodeError):
                plain = []
        return {"featured": featured, "benchmark": sample, "benchmark_fixed": bool(fixed),
                "benchmark_all": bench, "plain": plain}

    # -- search -------------------------------------------------------------------------------
    def _check_ready(self) -> None:
        if self.state != "ready":
            raise RuntimeError(self.error or f"PubLens is still starting: {self.message}")

    def search(self, query: str, **kwargs) -> dict:
        self._check_ready()
        result = self.engine.search(query, **kwargs)
        bench = result.get("benchmark")
        result["expert"] = self.expert_answer(bench["qid"] if bench else kwargs.get("qid"), query)
        return result

    def expert_answer(self, qid: str | None, query: str) -> dict | None:
        if qid and qid in self.corpus.questions:
            return {"qid": qid, **self.corpus.questions[qid]}
        found = self.corpus.find_query(query)
        if found and found in self.corpus.questions:
            return {"qid": found, **self.corpus.questions[found]}
        return self.reference.find(qid, query) if self.reference.loaded else None

    # -- overview -----------------------------------------------------------------------------
    def _pipeline(self, profile_name: str, top_k: int):
        from publens_ws3.config import load_config
        from publens_ws3.overview import OverviewPipeline
        profile = self.settings.profiles.get(profile_name)
        if profile is None:
            raise ValueError(f"Unknown overview profile '{profile_name}' "
                             f"(available: {', '.join(self.settings.profiles)})")
        key = (profile_name, top_k)
        with self._pipeline_lock:
            if key not in self._pipelines:
                overrides = {"generation.top_k": top_k}
                for item in profile.set:
                    k, _, v = item.partition("=")
                    overrides[k.strip()] = v.strip()
                cfg = load_config(self.settings.resolve(profile.config), overrides=overrides)
                for section in (cfg.llm, cfg.judge, cfg.grader):      # caches under the repo
                    section.cache_dir = str(self.settings.resolve(section.cache_dir))
                    if not self.settings.app.use_cache:
                        section.cache = False                         # live LLM calls
                self._pipelines[key] = OverviewPipeline(cfg)
            return self._pipelines[key]

    def overview(self, question: str, doc_ids: list[str], profile: str | None = None,
                 top_k: int | None = None, on_event=None) -> dict:
        profile = profile or self.settings.overview.profile
        top_k = top_k or self.settings.overview.top_k
        status = self.profile_status(self.settings.profiles[profile]) if profile in \
            self.settings.profiles else None
        if status and not status["available"]:
            raise RuntimeError(f"The '{profile}' overview profile needs an API key: "
                               f"{status['reason']}. Or switch to the offline profile.")
        hits = []
        for rank, doc_id in enumerate(doc_ids[:top_k], 1):
            doc = self.corpus.doc(doc_id)
            if doc is None:
                continue
            hits.append({"pmid": doc["doc_id"], "title": doc.get("title", ""),
                         "abstract": doc.get("text", ""), "year": doc.get("year"), "rank": rank})
        hits, back = alias_hits(hits)
        pipeline = self._pipeline(profile, top_k)

        def relay(stage, info):
            if on_event:
                on_event(stage, unalias(info, back))

        started = time.perf_counter()
        result = pipeline.run(question, hits, on_event=relay).to_dict()
        result = unalias(result, back)
        result["profile"] = profile
        result["profile_label"] = self.settings.profiles[profile].label
        result["judge"] = getattr(pipeline.verifier.scorer, "name", "")
        result["elapsed_s"] = round(time.perf_counter() - started, 2)
        return result

    # -- PubMed side by side ------------------------------------------------------------------
    @property
    def pubmed(self):
        if self._pubmed is None:
            from .pubmed import PubMed
            self._pubmed = PubMed(self.settings.cache_dir / "pubmed")
        return self._pubmed

    def pubmed_compare(self, query: str, qid: str | None = None, retmax: int = 10) -> dict:
        data = self.pubmed.best_match(query, retmax=retmax, use_cache=self.settings.app.use_cache)
        qid = qid or self.corpus.find_query(query)
        gold = set(self.corpus.relevant(qid))
        for r in data["results"]:
            r["in_corpus"] = r["pmid"] in self.corpus.position
            r["gold"] = r["pmid"] in gold
        data["gold_total"] = len(gold)
        data["gold_found"] = sum(r["gold"] for r in data["results"])
        data["url"] = "https://pubmed.ncbi.nlm.nih.gov/?term=" + quote_plus(query)
        return data
