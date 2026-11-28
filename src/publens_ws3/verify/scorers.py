"""Pair scorers: given (premise, hypothesis) pairs, return (support, contradiction) scores.

    LLMJudgeScorer   - a second LLM judges support (the verifier; see judge.py)
    LexicalScorer    - word-overlap baseline (no model, no network; used by tests and offline runs)
"""
from __future__ import annotations

from typing import Protocol

from ..text_utils import content_tokens


class PairScorer(Protocol):
    name: str

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        ...


class LexicalScorer:
    """Support proxy = share of the hypothesis's content words found in the premise.
    It cannot see negation or numbers, which is exactly why the LLM judge should beat it."""
    name = "lexical-overlap"

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        out = []
        for premise, hypothesis in pairs:
            h = set(content_tokens(hypothesis))
            if not h:
                out.append((0.0, 0.0))
                continue
            p = set(content_tokens(premise))
            out.append((len(h & p) / len(h), 0.0))
        return out


def build_scorer(cfg, judge_cfg=None) -> PairScorer:
    """cfg: VerifierConfig. judge_cfg: JudgeConfig, used when cfg.scorer == "llm_judge"."""
    kind = cfg.scorer.lower()
    if kind == "lexical":
        return LexicalScorer()
    if kind == "llm_judge":
        from ..config import JudgeConfig
        from ..llm import get_llm
        from .judge import LLMJudgeScorer
        jc = judge_cfg or JudgeConfig()
        # The judge's replies are cached on disk by CachedLLM (judge.cache_dir).
        return LLMJudgeScorer(get_llm(jc), jc.max_workers)
    raise ValueError(f"Unknown verifier.scorer '{cfg.scorer}' (use llm_judge or lexical)")
