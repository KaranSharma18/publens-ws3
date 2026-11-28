"""LLM-as-a-judge verifier: a second LLM reads the cited abstract and says whether it
supports the generated sentence.

Use a different model family from the generator (for example gpt-5.5 judging gemini output)
so the judge does not share the generator's blind spots. It plugs into the Verifier like any
other PairScorer: (premise, hypothesis) -> (P(supported), P(contradicted)). The judge returns a
verdict, not a probability, so scores are 1.0 or 0.0 and threshold sweeps have little effect.
"""
from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor

from ..parse import extract_json_object

JUDGE_PROMPT_VERSION = "j1"

JUDGE_SYSTEM = ("You are a strict biomedical fact-checker. You judge claims only against the "
                "evidence you are given, never against your own knowledge.")

JUDGE_TEMPLATE = """You check whether a claim from a medical literature overview is supported by the evidence.

Verdicts:
- "supported": every factual part of the claim (population, intervention or exposure, outcome, direction and size of the effect, numbers, and how certain the finding is) is stated in the evidence or follows directly from it.
- "contradicted": the evidence states the opposite of the claim, or gives a number, direction or conclusion that conflicts with it.
- "not_supported": anything else, including a claim that is only partly backed, overstates certainty, or generalizes beyond the studied population.

Use only the evidence below. Ignore the claim's citation tags.

EVIDENCE:
{premise}

CLAIM:
{hypothesis}

Return ONLY a JSON object: {{"verdict": "supported" | "contradicted" | "not_supported", "reason": "<one short sentence>"}}"""

VERDICT_SCORES = {
    "supported": (1.0, 0.0),
    "contradicted": (0.0, 1.0),
    "not_supported": (0.0, 0.0),
}


def build_judge_messages(premise: str, hypothesis: str) -> list[dict]:
    return [{"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": JUDGE_TEMPLATE.format(premise=premise,
                                                              hypothesis=hypothesis)}]


_THOUGHT_RE = re.compile(r"<(thought|think|thinking)>.*?</\1>", re.DOTALL | re.IGNORECASE)


def parse_judgement(raw: str) -> tuple[str | None, str]:
    """(verdict, reason). verdict is 'supported' | 'contradicted' | 'not_supported', or None
    if the reply is unusable. Visible reasoning blocks (Gemma's <thought>...</thought>) are
    ignored, so words inside them cannot be mistaken for the verdict."""
    raw = _THOUGHT_RE.sub("", raw or "").strip()
    obj = extract_json_object(raw or "")
    if isinstance(obj, dict):
        verdict = str(obj.get("verdict", "")).strip().lower().replace(" ", "_").replace("-", "_")
        if verdict in VERDICT_SCORES:
            return verdict, str(obj.get("reason") or "").strip()
    text = (raw or "").lower()
    for verdict in ("not_supported", "not supported", "contradicted", "supported"):
        if verdict in text:
            return verdict.replace(" ", "_"), (raw or "").strip()[:300]
    return None, ""


def parse_verdict(raw: str) -> str | None:
    return parse_judgement(raw)[0]


class LLMJudgeScorer:
    def __init__(self, llm, max_workers: int = 4):
        self.llm = llm
        self.max_workers = max(1, max_workers)
        self.name = f"llm-judge:{getattr(llm, 'name', '?')}:{JUDGE_PROMPT_VERSION}"
        self.failures = 0
        self._reasons: dict[tuple[str, str], str] = {}

    def reason(self, premise: str, hypothesis: str) -> str:
        """The judge's one-line explanation for a pair scored earlier ("" if none)."""
        return self._reasons.get((premise, hypothesis), "")

    def _judge_one(self, pair: tuple[str, str]) -> tuple[float, float] | Exception:
        premise, hypothesis = pair
        try:
            reply = self.llm.complete(build_judge_messages(premise, hypothesis))
        except Exception as exc:  # reported by score(); one failed call must not sink a run
            self._reasons[pair] = f"judge call failed: {exc}"[:300]
            return exc
        verdict, reason = parse_judgement(reply.text)
        if verdict is None:
            self.failures += 1
            self._reasons[pair] = f"unreadable judge reply: {reply.text[:200]}"
            print(f"[judge] unreadable verdict, counting as not_supported: {reply.text[:200]!r}",
                  file=sys.stderr)
            return VERDICT_SCORES["not_supported"]
        self._reasons[pair] = reason
        return VERDICT_SCORES[verdict]

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        if not pairs:
            return []
        if self.max_workers == 1 or len(pairs) == 1:
            raw = [self._judge_one(p) for p in pairs]
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                raw = list(pool.map(self._judge_one, pairs))
        errors = [r for r in raw if isinstance(r, Exception)]
        if errors and len(errors) == len(raw):
            raise errors[0]   # nothing worked (bad key, wrong model id, ...): fail loudly
        for e in errors:
            self.failures += 1
            print(f"[judge] call failed, counting as not_supported: {e}", file=sys.stderr)
        return [VERDICT_SCORES["not_supported"] if isinstance(r, Exception) else r for r in raw]
