"""Disk cache for LLM calls: same model + same messages + same parameters -> same reply.

Why: TAMU's API has a daily token allowance, demos must not wait on the network, and
reruns of an experiment should not change because the model is non-deterministic."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from .base import LLMResponse


class CachedLLM:
    def __init__(self, inner, cache_dir: str | Path, params_fingerprint: dict | None = None):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.params_fingerprint = params_fingerprint or {}
        self.hits = 0
        self.misses = 0

    @property
    def name(self) -> str:
        return self.inner.name

    def _key(self, messages: list[dict], params: dict) -> str:
        blob = json.dumps({"model": self.inner.name, "messages": messages,
                           "params": {**self.params_fingerprint, **params}},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def complete(self, messages: list[dict], **params) -> LLMResponse:
        key = self._key(messages, params)
        path = self._path(key)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.hits += 1
            resp = data["response"]
            return LLMResponse(text=resp["text"], model=resp.get("model", self.name),
                               usage=resp.get("usage", {}), latency_s=0.0, cached=True)
        self.misses += 1
        response = self.inner.complete(messages, **params)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": self.name,
                  "params": {**self.params_fingerprint, **params}, "messages": messages,
                  "response": response.to_dict()}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        return response

    def list_models(self) -> list[str]:
        return self.inner.list_models()
