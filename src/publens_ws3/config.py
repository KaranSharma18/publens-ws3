"""Configuration: TOML file + environment variables + command-line overrides.

Order of precedence (last wins):
    built-in defaults  <  configs/default.toml (or --config)  <  env vars  <  --set key=value
"""
from __future__ import annotations

import json
import os
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "default.toml"


@dataclass
class LLMConfig:
    provider: str = "openai_compatible"
    base_url: str = "https://chat-api.tamu.ai/openai"
    model: str = "protected.gemini-3.5-flash"
    api_key_env: str = "LLM_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 16384
    timeout_s: float = 120.0
    max_retries: int = 4
    json_mode: bool = False
    extra_body: dict = field(default_factory=dict)
    requests_per_minute: float = 0.0   # 0 = no limit; set it for free-tier APIs
    cache: bool = True
    cache_dir: str = "cache/llm"


@dataclass
class JudgeConfig(LLMConfig):
    """The LLM that verifies sentences when verifier.scorer = "llm_judge". Same keys as [llm],
    plus max_workers (parallel judge calls). Use a different model family from the generator."""
    model: str = "protected.gpt-5.5"
    temperature: float = 1.0
    max_tokens: int = 2048
    cache_dir: str = "cache/judge"
    max_workers: int = 4


@dataclass
class GraderConfig(LLMConfig):
    """The LLM that compares overviews with BioASQ expert answers (`ws3 grade`). Same keys as
    [llm]. Default: Claude Opus 5, a third model family besides the generator and the judge."""
    model: str = "protected.Claude-Opus-5"
    max_tokens: int = 4096
    cache_dir: str = "cache/grade"
    max_workers: int = 4


@dataclass
class GenerationConfig:
    top_k: int = 8
    max_abstract_chars: int = 2500
    output_format: str = "json"
    min_sentences: int = 3
    max_sentences: int = 6
    prompt_version: str = "v1"
    parse_retries: int = 1


@dataclass
class VerifierConfig:
    scorer: str = "llm_judge"
    window_size: int = 3
    window_stride: int = 1
    include_title: bool = True
    include_full_abstract: bool = True
    title_in_windows: bool = True
    threshold: float = 0.5
    contradiction_threshold: float = 0.5
    combine_citations: bool = True


@dataclass
class RepairConfig:
    mode: str = "none"


@dataclass
class PubMedConfig:
    api_key_env: str = "NCBI_API_KEY"
    email: str = ""
    tool: str = "publens-ws3"
    cache_dir: str = "cache/pubmed"
    requests_per_second: float = 3.0


@dataclass
class PathsConfig:
    results_dir: str = "results"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    judge: JudgeConfig = field(default_factory=JudgeConfig)
    grader: GraderConfig = field(default_factory=GraderConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    repair: RepairConfig = field(default_factory=RepairConfig)
    pubmed: PubMedConfig = field(default_factory=PubMedConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    def fingerprint(self) -> dict:
        """The settings that change results; stored in every output for reproducibility."""
        return {
            "llm_provider": self.llm.provider,
            "llm_model": self.llm.model,
            "temperature": self.llm.temperature,
            "prompt_version": self.generation.prompt_version,
            "output_format": self.generation.output_format,
            "top_k": self.generation.top_k,
            "scorer": self.verifier.scorer,
            "judge_model": self.judge.model if self.verifier.scorer == "llm_judge" else None,
            "threshold": self.verifier.threshold,
            "window_size": self.verifier.window_size,
            "combine_citations": self.verifier.combine_citations,
            "repair": self.repair.mode,
        }


# Environment variables that override config values (handy for secrets-adjacent settings).
ENV_OVERRIDES = {
    "LLM_PROVIDER": ("llm", "provider"),
    "LLM_BASE_URL": ("llm", "base_url"),
    "LLM_MODEL": ("llm", "model"),
    "JUDGE_MODEL": ("judge", "model"),
    "JUDGE_BASE_URL": ("judge", "base_url"),
    "GRADER_MODEL": ("grader", "model"),
}


def _parse_value(raw: str) -> Any:
    """Parse a --set value: JSON first (numbers, true/false, objects), else plain string."""
    lowered = raw.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _coerce(current: Any, value: Any) -> Any:
    """Coerce an override to the type of the existing field when it is obvious."""
    if isinstance(current, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool) and isinstance(value, (int, float, str)):
        try:
            return int(value)
        except ValueError:
            return float(value)
    if isinstance(current, float) and isinstance(value, (int, float, str)):
        return float(value)
    if isinstance(current, str) and not isinstance(value, str):
        return str(value)
    return value


def _apply(cfg: Config, section: str, key: str, value: Any) -> None:
    if not hasattr(cfg, section):
        raise KeyError(f"Unknown config section '{section}'")
    sec = getattr(cfg, section)
    if not hasattr(sec, key):
        valid = ", ".join(f.name for f in fields(sec))
        raise KeyError(f"Unknown key '{section}.{key}'. Valid keys: {valid}")
    setattr(sec, key, _coerce(getattr(sec, key), value))


def load_dotenv(path: str | Path = ".env") -> None:
    """Read KEY=VALUE lines from a .env file into os.environ (existing variables win).
    Lets Windows users keep LLM_API_KEY / NCBI_API_KEY in a file instead of the shell."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _apply_toml(cfg: Config, toml_path: Path) -> None:
    with open(toml_path, "rb") as fh:
        data = tomllib.load(fh)
    for section, values in data.items():
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            _apply(cfg, section, key, value)


def load_config(path: str | Path | None = None, overrides: list[str] | dict | None = None,
                use_env: bool = True) -> Config:
    """Load configuration.

    path       optional TOML file applied ON TOP of configs/default.toml, so it only needs
               the settings it changes (see configs/offline.toml).
    overrides  list of "section.key=value" strings, or a dict {"section.key": value}.
    """
    cfg = Config()
    if DEFAULT_CONFIG_PATH.exists():
        _apply_toml(cfg, DEFAULT_CONFIG_PATH)
    if path:
        toml_path = Path(path)
        if not toml_path.exists():
            raise FileNotFoundError(f"Config file not found: {toml_path}")
        if toml_path.resolve() != DEFAULT_CONFIG_PATH.resolve():
            _apply_toml(cfg, toml_path)

    if use_env:
        load_dotenv(".env")
        if PACKAGE_ROOT.joinpath(".env").exists():
            load_dotenv(PACKAGE_ROOT / ".env")
        for env_name, (section, key) in ENV_OVERRIDES.items():
            if os.environ.get(env_name):
                _apply(cfg, section, key, os.environ[env_name])

    if overrides:
        items = overrides.items() if isinstance(overrides, dict) else (
            _split_override(o) for o in overrides)
        for dotted, value in items:
            if "." not in dotted:
                raise ValueError(f"Override must look like section.key=value, got '{dotted}'")
            section, key = dotted.split(".", 1)
            _apply(cfg, section, key, _parse_value(value) if isinstance(value, str) else value)
    return cfg


def _split_override(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise ValueError(f"Override must look like section.key=value, got '{text}'")
    key, value = text.split("=", 1)
    return key.strip(), value


def config_from_any(config: "Config | str | Path | dict | None") -> Config:
    """Accept a Config, a path to a TOML file, a dict of overrides, or None (defaults)."""
    if config is None:
        return load_config()
    if isinstance(config, Config):
        return config
    if isinstance(config, dict):
        return load_config(overrides=config)
    return load_config(path=config)


def is_config(obj: Any) -> bool:
    return is_dataclass(obj) and isinstance(obj, Config)
