"""Client for any OpenAI-compatible chat API: TAMU AI Chat, Google's Gemini OpenAI endpoint,
Ollama, vLLM. Uses plain `requests`, so no SDK is needed."""
from __future__ import annotations

import random
import re
import threading
import time

import requests

from .base import LLMError, LLMResponse

RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def _join_sse(body: str) -> dict | None:
    """Rebuild a normal chat response from a streamed (server-sent events) body."""
    import json
    if not body.lstrip().startswith("data:"):
        return None
    parts: list[str] = []
    model, usage, finish = None, {}, None
    for line in body.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if not chunk or chunk == "[DONE]":
            continue
        try:
            obj = json.loads(chunk)
        except ValueError:
            continue
        model = obj.get("model") or model
        usage = obj.get("usage") or usage
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            if isinstance(delta.get("content"), str):
                parts.append(delta["content"])
            finish = choice.get("finish_reason") or finish
    return {"model": model, "usage": usage,
            "choices": [{"message": {"content": "".join(parts)}, "finish_reason": finish}]}


class RateLimiter:
    """Spaces requests at least 60/rpm seconds apart, across threads (free-tier APIs)."""

    def __init__(self, requests_per_minute: float = 0.0):
        self.interval = 60.0 / requests_per_minute if requests_per_minute > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        if not self.interval:
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.interval
        if start > now:
            time.sleep(start - now)


def _extract_text(data: dict) -> str:
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise LLMError(f"Unexpected response shape: {str(data)[:300]}") from None
    content = message.get("content")
    if isinstance(content, list):   # some gateways return content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""


class OpenAICompatibleClient:
    def __init__(self, base_url: str, model: str, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 4096, timeout_s: float = 120.0,
                 max_retries: int = 4, json_mode: bool = False, extra_body: dict | None = None,
                 session: requests.Session | None = None, requests_per_minute: float = 0.0):
        self.base_url = base_url.rstrip("/")
        for suffix in ("/chat/completions", "/completions"):
            if self.base_url.endswith(suffix):
                self.base_url = self.base_url[: -len(suffix)]
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.json_mode = json_mode
        self.extra_body = dict(extra_body or {})
        self.session = session or requests.Session()
        self.limiter = RateLimiter(requests_per_minute)

    @property
    def name(self) -> str:
        return self.model

    def _headers(self) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        url = self.base_url + path
        last_error = None
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            try:
                resp = self.session.request(method, url, headers=self._headers(),
                                            timeout=self.timeout_s, **kwargs)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            else:
                if resp.status_code < 400:
                    return resp
                if resp.status_code not in RETRY_STATUS:
                    hint = ""
                    if resp.status_code in (401, 403):
                        hint = " (check the API key in your environment variable)"
                    elif resp.status_code == 404:
                        hint = " (check llm.base_url and llm.model; try `ws3 llm-models`)"
                    elif resp.status_code == 400 and self.json_mode:
                        hint = " (the gateway may not support json_mode; set llm.json_mode=false)"
                    raise LLMError(f"HTTP {resp.status_code} from {url}{hint}: {resp.text[:500]}")
                last_error = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if resp.status_code == 429 and "PerDay" in resp.text:
                    raise LLMError(f"Daily quota used up for {self.model} (HTTP 429). Wait for the "
                                   "quota to reset or switch model: " + resp.text[:300])
                retry_after = resp.headers.get("Retry-After")
                hinted = _RETRY_DELAY_RE.search(resp.text)   # Gemini puts it in the body
                delay = (float(retry_after) if retry_after and retry_after.isdigit()
                         else float(hinted.group(1)) if hinted else None)
                if delay is not None and attempt < self.max_retries:
                    time.sleep(min(delay + 1.0, 90.0))
                    continue
            if attempt < self.max_retries:
                time.sleep(min(2 ** attempt, 30) + random.uniform(0, 0.5))
        raise LLMError(f"LLM request failed after {self.max_retries + 1} attempts: {last_error}")

    def complete(self, messages: list[dict], **params) -> LLMResponse:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,   # some gateways (TAMU) stream unless told not to
        }
        if self.json_mode:
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.extra_body)
        payload.update(params)
        start = time.perf_counter()
        resp = self._request("POST", "/chat/completions", json=payload)
        latency = time.perf_counter() - start
        try:
            data = resp.json()
        except ValueError:
            data = _join_sse(resp.text)
            if data is None:
                raise LLMError(f"Response was not JSON: {resp.text[:300]}") from None
        text = _extract_text(data)
        if not text.strip():
            finish = (data.get("choices") or [{}])[0].get("finish_reason")
            raise LLMError(
                f"Empty reply (finish_reason={finish}). If the model 'thinks' before answering, "
                f"raise llm.max_tokens or set llm.extra_body={{\"reasoning_effort\": \"low\"}}.")
        return LLMResponse(text=text, model=data.get("model") or self.model,
                           usage=data.get("usage") or {}, latency_s=latency)

    def list_models(self) -> list[str]:
        resp = self._request("GET", "/models")
        data = resp.json()
        items = data.get("data", data) if isinstance(data, dict) else data
        return sorted(str(m.get("id", m)) if isinstance(m, dict) else str(m) for m in items)
