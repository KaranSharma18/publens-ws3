"""Steps 1-2 of WS3: pick the evidence, ask the LLM for a cited overview, parse it."""
from __future__ import annotations

from dataclasses import dataclass, field

from .config import GenerationConfig
from .llm.base import LLMResponse
from .parse import ParsedOutput, parse_output
from .prompts import build_messages, build_retry_message
from .schemas import Hit


@dataclass
class GenerationResult:
    parsed: ParsedOutput
    raw: str
    messages: list[dict]
    responses: list[LLMResponse] = field(default_factory=list)

    @property
    def usage(self) -> dict:
        total: dict = {}
        for r in self.responses:
            for k, v in (r.usage or {}).items():
                if isinstance(v, (int, float)):
                    total[k] = total.get(k, 0) + v
        return total

    @property
    def latency_s(self) -> float:
        return sum(r.latency_s for r in self.responses)

    @property
    def all_cached(self) -> bool:
        return bool(self.responses) and all(r.cached for r in self.responses)


def select_hits(hits, top_k: int) -> list[Hit]:
    """Top-k unique hits that have some text. Keeps the retriever's order."""
    selected: list[Hit] = []
    seen: set[str] = set()
    for h in hits or []:
        hit = Hit.from_dict(h) if not isinstance(h, Hit) else h
        if hit.pmid in seen or not (hit.abstract or hit.title):
            continue
        selected.append(hit)
        seen.add(hit.pmid)
        if len(selected) >= top_k:
            break
    return selected


def generate(question: str, hits: list[Hit], llm, cfg: GenerationConfig) -> GenerationResult:
    messages = build_messages(question, hits, cfg.output_format, cfg.min_sentences,
                              cfg.max_sentences, cfg.max_abstract_chars)
    response = llm.complete(messages)
    responses = [response]
    parsed = parse_output(response.text, cfg.output_format)
    attempts = 0
    # "text_fallback" means a JSON reply was expected but none was found: usually the model ran
    # out of tokens while reasoning and the gateway returned the tail of its thoughts. Re-ask.
    while parsed.mode in ("empty", "text_fallback") and attempts < cfg.parse_retries:
        attempts += 1
        retry = messages + [{"role": "assistant", "content": response.text},
                            build_retry_message(cfg.output_format)]
        response = llm.complete(retry)
        responses.append(response)
        parsed = parse_output(response.text, cfg.output_format)
    return GenerationResult(parsed=parsed, raw=response.text, messages=messages,
                            responses=responses)
