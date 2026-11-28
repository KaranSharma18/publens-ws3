from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


class LLMError(RuntimeError):
    """Raised when the LLM call fails after retries or returns nothing usable."""


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: dict = field(default_factory=dict)   # prompt_tokens / completion_tokens / total_tokens
    latency_s: float = 0.0
    cached: bool = False

    def to_dict(self) -> dict:
        return {"text": self.text, "model": self.model, "usage": self.usage,
                "latency_s": round(self.latency_s, 3), "cached": self.cached}


class LLMClient(Protocol):
    name: str

    def complete(self, messages: list[dict], **params) -> LLMResponse:
        ...
