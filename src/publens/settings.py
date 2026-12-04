"""PubLens product settings.

Precedence (last wins):
    built-in defaults  <  configs/publens.toml  <  environment variables  <  command-line flags

The LLM settings for the AI overview are NOT here: each overview *profile* points at one of the
WS3 config files (configs/default.toml, configs/gemini.toml, ...), so WS3 keeps a single source of
truth for models, prompts and the judge.
"""
from __future__ import annotations

import os
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = REPO_ROOT / "configs" / "publens.toml"


@dataclass
class CorpusSettings:
    # The folder with documents.jsonl (+ optional queries.json, qrels.json, questions.json).
    path: str = "corpora/bioasq_demo"
    # Indexes live in <index_root>/<corpus folder name>/ and are rebuilt when the corpus changes.
    index_root: str = "indexes"


@dataclass
class RetrievalSettings:
    # BM25: bm25s, Lucene variant, title and abstract indexed separately (as in WS2's bm25.py).
    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    tie_breaker: float = 0.5          # score = max(title, text) + 0.5 * min(title, text)
    # MedCPT dense retrieval + cross-encoder (as in WS2's medcpt.py / cross_encoder.py).
    query_model: str = "ncbi/MedCPT-Query-Encoder"
    article_model: str = "ncbi/MedCPT-Article-Encoder"
    cross_model: str = "ncbi/MedCPT-Cross-Encoder"
    query_max_length: int = 64
    article_max_length: int = 512
    cross_max_length: int = 512
    # Pipeline depths.
    first_stage_depth: int = 1000     # candidates from BM25 and from MedCPT (WS2 used 1000)
    rrf_k: int = 60                   # reciprocal rank fusion constant (WS2 used 60)
    rerank_depth: int = 20            # fused candidates re-scored by the cross-encoder
    results: int = 20                 # results returned to the UI
    # Hardware.
    device: str = "auto"              # auto | cpu | cuda
    threads: int = 0                  # torch CPU threads; 0 = all logical cores
    precision: str = "fp32"           # fp32 (as evaluated) | bf16 (faster on recent CPUs)
    encode_batch_size: int = 16
    rerank_batch_size: int = 16


@dataclass
class OverviewSettings:
    enabled: bool = True
    profile: str = "tamu"             # a key of [profiles]
    top_k: int = 8                    # top reranked abstracts given to the LLM


@dataclass
class AppSettings:
    host: str = "127.0.0.1"
    port: int = 8000
    open_browser: bool = True
    # Optional BioASQ file used to show the expert answer for benchmark questions.
    bioasq_reference: str = "data/bioasq/raw/training14b.json"
    # Extra plain-language example questions shown on the home page.
    examples_file: str = "data/dev_questions.json"
    # Live PubMed comparison panel (NCBI E-utilities).
    pubmed_compare: bool = True
    # false: every search, re-ranking, AI overview and PubMed comparison runs live (nothing is
    # read from or written to the caches). true: repeated questions answer instantly from cache.
    use_cache: bool = False
    cache_dir: str = "cache/publens"


@dataclass
class Profile:
    name: str
    label: str
    config: str                       # WS3 config file (relative to the repo root)
    set: list[str] = field(default_factory=list)       # extra WS3 overrides "section.key=value"
    requires_env: list[str] = field(default_factory=list)
    description: str = ""


DEFAULT_PROFILES = {
    "tamu": Profile("tamu", "TAMU AI Chat · Gemini 3.5 Flash + GPT-5.5 judge",
                    "configs/default.toml", requires_env=["LLM_API_KEY"],
                    description="The configuration evaluated in the WS3 report."),
    "tamu_claude": Profile("tamu_claude", "TAMU AI Chat · Claude Sonnet 5 + GPT-5.5 judge",
                           "configs/tamu_claude.toml", requires_env=["LLM_API_KEY"],
                           description="Fallback if TAMU's Gemini is busy; same GPT-5.5 judge."),
    "gemini": Profile("gemini", "Google AI Studio · Gemini 3.5 Flash + Gemma 4 judge",
                      "configs/gemini.toml", requires_env=["GEMINI_API_KEY"],
                      description="Free-tier fallback; the Gemma judge is slow (30-60 s)."),
    "offline": Profile("offline", "Offline demo · extractive mock writer + mock judge",
                       "configs/offline_judge.toml",
                       description="No network or keys. Copies sentences from the abstracts."),
}


@dataclass
class Settings:
    corpus: CorpusSettings = field(default_factory=CorpusSettings)
    retrieval: RetrievalSettings = field(default_factory=RetrievalSettings)
    overview: OverviewSettings = field(default_factory=OverviewSettings)
    app: AppSettings = field(default_factory=AppSettings)
    profiles: dict[str, Profile] = field(default_factory=lambda: dict(DEFAULT_PROFILES))
    source: str = ""

    # -- paths ---------------------------------------------------------------------------
    @staticmethod
    def resolve(path: str | Path) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else (REPO_ROOT / p)

    @property
    def corpus_path(self) -> Path:
        return self.resolve(self.corpus.path)

    @property
    def index_dir(self) -> Path:
        return self.resolve(self.corpus.index_root) / self.corpus_path.name

    @property
    def cache_dir(self) -> Path:
        return self.resolve(self.app.cache_dir)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["corpus_path"] = str(self.corpus_path)
        d["index_dir"] = str(self.index_dir)
        return d


_SECTIONS = {"corpus": CorpusSettings, "retrieval": RetrievalSettings,
             "overview": OverviewSettings, "app": AppSettings}

ENV_OVERRIDES = {
    "PUBLENS_CORPUS": ("corpus", "path"),
    "PUBLENS_PROFILE": ("overview", "profile"),
    "PUBLENS_PORT": ("app", "port"),
    "PUBLENS_HOST": ("app", "host"),
    "PUBLENS_DEVICE": ("retrieval", "device"),
    "PUBLENS_PRECISION": ("retrieval", "precision"),
    "PUBLENS_RERANK_DEPTH": ("retrieval", "rerank_depth"),
    "PUBLENS_USE_CACHE": ("app", "use_cache"),
}


def _coerce(current: Any, value: Any) -> Any:
    if isinstance(current, bool):
        return value if isinstance(value, bool) else str(value).strip().lower() in ("1", "true", "yes", "on")
    if isinstance(current, int):
        return int(value)
    if isinstance(current, float):
        return float(value)
    if isinstance(current, str):
        return str(value)
    return value


def set_value(settings: Settings, dotted: str, value: Any) -> None:
    section, _, key = dotted.partition(".")
    if section not in _SECTIONS:
        raise KeyError(f"Unknown settings section '{section}' (use {', '.join(_SECTIONS)})")
    obj = getattr(settings, section)
    if not hasattr(obj, key):
        valid = ", ".join(f.name for f in fields(obj))
        raise KeyError(f"Unknown setting '{dotted}'. Valid keys: {valid}")
    setattr(obj, key, _coerce(getattr(obj, key), value))


def load_settings(path: str | Path | None = None, overrides: dict[str, Any] | None = None,
                  use_env: bool = True) -> Settings:
    settings = Settings()
    toml_path = Path(path) if path else DEFAULT_SETTINGS_PATH
    if toml_path.exists():
        data = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        for section, values in data.items():
            if section == "profiles" and isinstance(values, dict):
                for name, spec in values.items():
                    settings.profiles[name] = Profile(name=name, **spec)
            elif isinstance(values, dict):
                for key, value in values.items():
                    set_value(settings, f"{section}.{key}", value)
        settings.source = str(toml_path)
    elif path:
        raise FileNotFoundError(f"Settings file not found: {toml_path}")
    if use_env:
        from publens_ws3.config import load_dotenv
        load_dotenv(REPO_ROOT / ".env")
        for env, dotted in ENV_OVERRIDES.items():
            if os.environ.get(env):
                set_value(settings, ".".join(dotted), os.environ[env])
    for dotted, value in (overrides or {}).items():
        if value is not None:
            set_value(settings, dotted, value)
    return settings
