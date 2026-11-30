"""The WS3 entry point.

    from publens_ws3 import overview
    result = overview(question, hits)          # hits = WS2 search() output (list of dicts)

`result` is a JSON-ready dict: question, answerable, sentences[{text, pmids, verdicts,
supported, ...}], dropped_pmids, evidence, meta. See schemas/overview.schema.json.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable

from .config import Config, config_from_any
from .generate import generate, select_hits
from .llm import get_llm
from .parse import parse_output
from .prompts import build_repair_messages
from .schemas import Hit, OverviewResult, ParsedSentence, SentenceResult
from .verify import Verifier, build_scorer

NO_HITS_TEXT = "No abstracts were retrieved for this question."
ABSTAIN_TEXT = "The retrieved abstracts do not answer this question."
PARSE_FAIL_TEXT = "The overview could not be generated for this question."


class OverviewPipeline:
    def __init__(self, config: Config | str | dict | None = None, llm=None, scorer=None):
        self.cfg = config_from_any(config)
        self.llm = llm if llm is not None else get_llm(self.cfg)
        self._scorer = scorer
        self._verifier: Verifier | None = None

    @property
    def verifier(self) -> Verifier:
        if self._verifier is None:
            scorer = self._scorer
            if scorer is None:
                scorer = build_scorer(self.cfg.verifier, self.cfg.judge)
            self._verifier = Verifier(scorer, self.cfg.verifier)
        return self._verifier

    def _abstain(self, question: str, text: str, hits: list[Hit], meta: dict,
                 qid: str | None, raw: str = "") -> OverviewResult:
        sentence = SentenceResult(index=0, text=text, pmids=[], raw_pmids=[], dropped_pmids=[],
                                  support_mode="abstention")
        return OverviewResult(question=question, sentences=[sentence], answerable=False,
                              given_pmids=[h.pmid for h in hits],
                              evidence=[h.to_dict() for h in hits], raw_output=raw, meta=meta,
                              qid=qid)

    def run(self, question: str, hits, qid: str | None = None,
            on_event: Callable[[str, dict], None] | None = None) -> OverviewResult:
        """on_event(stage, info), optional: progress for a live UI. Stages: "generating",
        "draft" (parsed, not yet verified sentences), "verifying", "repairing"."""
        def emit(stage: str, info: dict) -> None:
            if on_event is not None:
                try:
                    on_event(stage, info)
                except Exception:   # a UI problem must never break the pipeline
                    pass

        t_start = time.perf_counter()
        cfg = self.cfg
        selected = select_hits(hits, cfg.generation.top_k)
        meta: dict = {"config": cfg.fingerprint(), "n_given": len(selected),
                      "llm": getattr(self.llm, "name", "?")}
        if not selected:
            meta["timings"] = {"total_s": round(time.perf_counter() - t_start, 3)}
            return self._abstain(question, NO_HITS_TEXT, selected, meta, qid)

        emit("generating", {"abstracts": len(selected), "model": meta["llm"]})
        gen = generate(question, selected, self.llm, cfg.generation)
        t_llm = time.perf_counter()
        meta.update({"parse_mode": gen.parsed.mode, "llm_calls": len(gen.responses),
                     "llm_cached": gen.all_cached, "usage": gen.usage,
                     "llm_model_reported": gen.responses[-1].model if gen.responses else None})
        if gen.parsed.mode == "empty":
            meta["error"] = gen.parsed.error or "empty output"
            meta["timings"] = {"llm_s": round(gen.latency_s, 3),
                               "total_s": round(time.perf_counter() - t_start, 3)}
            return self._abstain(question, PARSE_FAIL_TEXT, selected, meta, qid, gen.raw)

        parsed_sentences = gen.parsed.sentences or [ParsedSentence(ABSTAIN_TEXT, [])]
        # Trust the model's own "answerable" flag: if it claims an answer but cites nothing
        # valid, its sentences count as unsupported (a failure), not as an abstention.
        answerable = gen.parsed.answerable
        given = {h.pmid for h in selected}
        emit("draft", {"answerable": answerable, "cached": gen.all_cached,
                       "notes_disagreement": gen.parsed.notes_disagreement,
                       "sentences": [{"text": s.text, "pmids": list(s.raw_pmids)}
                                     for s in parsed_sentences]})
        emit("verifying", {"checks": sum(p in given for s in parsed_sentences for p in s.raw_pmids),
                           "judge": getattr(self.verifier.scorer, "name", "?")})
        sentences = self.verifier.verify(parsed_sentences, selected, answerable)
        t_verify = time.perf_counter()
        raw_output = gen.raw

        repair_mode = cfg.repair.mode.lower()
        needs_repair = answerable and any(
            not s.supported and s.support_mode != "abstention" for s in sentences)
        if repair_mode != "none" and needs_repair:
            emit("repairing", {"mode": repair_mode})
            first_pass = [s.to_dict() for s in sentences]
            scored = [s for s in sentences if s.support_mode != "abstention"]
            first_rate = sum(s.supported for s in scored) / len(scored) if scored else None
            repair_info = {"mode": repair_mode, "first_pass": first_pass,
                           "first_pass_support_rate": first_rate, "applied": False}
            if repair_mode == "drop":
                kept = [s for s in sentences if s.supported]
                for i, s in enumerate(kept):
                    s.index = i
                repair_info["applied"] = True
                if kept:
                    sentences = kept
                else:
                    answerable = False
                    sentences = [SentenceResult(0, ABSTAIN_TEXT, [], [], [],
                                                support_mode="abstention")]
            elif repair_mode == "regenerate":
                previous = [{"text": s.text, "pmids": s.pmids, "supported": s.supported}
                            for s in sentences]
                g = cfg.generation
                msgs = build_repair_messages(question, selected, previous, gen.raw,
                                             g.output_format, g.min_sentences, g.max_sentences,
                                             g.max_abstract_chars)
                resp = self.llm.complete(msgs)
                reparsed = parse_output(resp.text, g.output_format)
                repair_info["llm_cached"] = resp.cached
                if reparsed.mode != "empty" and reparsed.sentences:
                    sentences = self.verifier.verify(reparsed.sentences, selected,
                                                     reparsed.answerable)
                    answerable = reparsed.answerable
                    raw_output = resp.text
                    repair_info["applied"] = True
                else:
                    repair_info["error"] = "repair output could not be parsed; kept first pass"
            elif repair_mode != "none":
                raise ValueError(f"Unknown repair.mode '{cfg.repair.mode}'")
            meta["repair"] = repair_info

        t_end = time.perf_counter()
        meta["timings"] = {"llm_s": round(gen.latency_s, 3),
                           "verify_s": round(t_verify - t_llm, 3),
                           "total_s": round(t_end - t_start, 3)}
        return OverviewResult(question=question, sentences=sentences, answerable=answerable,
                              notes_disagreement=gen.parsed.notes_disagreement,
                              given_pmids=[h.pmid for h in selected],
                              evidence=[h.to_dict() for h in selected], raw_output=raw_output,
                              meta=meta, qid=qid)


_PIPELINES: dict[str, OverviewPipeline] = {}


def get_pipeline(config: Config | str | dict | None = None) -> OverviewPipeline:
    cfg = config_from_any(config)
    key = json.dumps(cfg.to_dict(), sort_keys=True, default=str)
    if key not in _PIPELINES:
        _PIPELINES[key] = OverviewPipeline(cfg)
    return _PIPELINES[key]


def overview(question: str, hits, config: Config | str | dict | None = None,
             qid: str | None = None) -> dict:
    """WS4 calls this. Models are loaded once and reused across calls."""
    return get_pipeline(config).run(question, hits, qid=qid).to_dict()


def render_text(result: dict, show_scores: bool = True) -> str:
    """Plain-text rendering for the terminal (and a reference for the UI)."""
    lines = [f"Q: {result['question']}", ""]
    for s in result["sentences"]:
        mode = s.get("support_mode")
        if mode == "abstention":
            mark = "[ - ]"
        elif s.get("supported"):
            mark = "[ OK]"
        elif s.get("contradicted"):
            mark = "[!! ]"
        else:
            mark = "[ ? ]"
        cites = ", ".join(s.get("pmids") or [])
        line = f"{mark} {s['text']}"
        if cites:
            line += f" [PMID {cites}]"
        if show_scores and s.get("verdicts"):
            scores = ", ".join(f"{p}: {v:.2f}" for p, v in s["verdicts"].items())
            line += f"   (support {scores})"
        if s.get("dropped_pmids"):
            line += f"   (dropped: {', '.join(s['dropped_pmids'])})"
        if mode == "uncited":
            line += "   (no valid citation)"
        lines.append(line)
        if show_scores:
            for p, d in (s.get("details") or {}).items():
                if d.get("reason"):
                    lines.append(f"        judge on {p}: {d['reason']}")
    rate = result.get("support_rate")
    lines.append("")
    lines.append("Legend: OK supported, ? not supported, !! contradicted, - abstention")
    if rate is not None:
        lines.append(f"Supported sentences: {rate:.0%}")
    return "\n".join(lines)
