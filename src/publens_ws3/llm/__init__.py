"""LLM clients. `get_llm(config)` builds the right one from the [llm] config section."""
from __future__ import annotations

import os

from ..config import Config, LLMConfig
from .base import LLMClient, LLMError, LLMResponse
from .cache import CachedLLM
from .mock import MockLLM
from .openai_compat import OpenAICompatibleClient

PROVIDER_DEFAULT_URLS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "ollama": "http://localhost:11434/v1",
}

__all__ = ["get_llm", "LLMClient", "LLMError", "LLMResponse", "MockLLM",
           "OpenAICompatibleClient", "CachedLLM"]


def get_llm(config: Config | LLMConfig, use_cache: bool | None = None):
    cfg = config.llm if isinstance(config, Config) else config
    provider = cfg.provider.lower()
    if provider == "mock":
        inner = MockLLM(inject=(cfg.extra_body or {}).get("mock_inject", []))
    elif provider in ("openai_compatible", "openai", "tamu", "gemini", "ollama", "vllm"):
        base_url = cfg.base_url
        if provider in PROVIDER_DEFAULT_URLS and (not base_url or "tamu.ai" in base_url):
            base_url = PROVIDER_DEFAULT_URLS[provider]
        api_key = os.environ.get(cfg.api_key_env or "", "") or None
        if provider == "gemini" and not api_key:
            api_key = os.environ.get("GEMINI_API_KEY") or None
        extra = {k: v for k, v in (cfg.extra_body or {}).items() if k != "mock_inject"}
        inner = OpenAICompatibleClient(
            base_url=base_url, model=cfg.model, api_key=api_key, temperature=cfg.temperature,
            max_tokens=cfg.max_tokens, timeout_s=cfg.timeout_s, max_retries=cfg.max_retries,
            json_mode=cfg.json_mode, extra_body=extra,
            requests_per_minute=cfg.requests_per_minute)
    else:
        raise ValueError(f"Unknown llm.provider '{cfg.provider}'. "
                         "Use openai_compatible, gemini, ollama or mock.")
    cache = cfg.cache if use_cache is None else use_cache
    if cache and provider != "mock":
        fingerprint = {"temperature": cfg.temperature, "max_tokens": cfg.max_tokens,
                       "json_mode": cfg.json_mode,
                       "extra_body": {k: v for k, v in (cfg.extra_body or {}).items()}}
        return CachedLLM(inner, cfg.cache_dir, fingerprint)
    return inner
