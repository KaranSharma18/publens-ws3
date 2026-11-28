from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from publens_ws3.config import load_config  # noqa: E402
from publens_ws3.data import JsonAbstractStore, load_questions  # noqa: E402

SAMPLE = ROOT / "data" / "sample"


@pytest.fixture
def sample_questions():
    return load_questions(SAMPLE / "bioasq_sample.json")


@pytest.fixture
def store():
    return JsonAbstractStore(SAMPLE / "abstracts.json")


@pytest.fixture
def sample_hits(store, sample_questions):
    """{qid: [Hit]} using the gold abstracts of the synthetic questions."""
    return {q.id: store.get_hits(q.gold_pmids) for q in sample_questions}


@pytest.fixture
def make_cfg(tmp_path):
    """Offline config: mock LLM + lexical scorer, caches inside tmp_path."""
    def _make(**overrides):
        base = {
            "llm.provider": "mock",
            "llm.cache_dir": str(tmp_path / "cache" / "llm"),
            "verifier.scorer": "lexical",
            "verifier.cache_dir": str(tmp_path / "cache" / "nli"),
            "pubmed.cache_dir": str(tmp_path / "cache" / "pubmed"),
        }
        base.update(overrides)
        return load_config(overrides=base, use_env=False)
    return _make


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path
