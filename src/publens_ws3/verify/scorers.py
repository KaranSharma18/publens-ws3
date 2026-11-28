"""Pair scorers: given (premise, hypothesis) pairs, return (entailment, contradiction) probabilities.

    HFNLIScorer      - DeBERTa-v3 NLI via Hugging Face transformers (the main verifier)
    LexicalScorer    - word-overlap baseline (no ML; also what tests use)
    MiniCheckScorer  - optional MiniCheck fact-checker, for the verifier bake-off
    CachedScorer     - wraps any scorer with an SQLite cache so reruns are instant
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Protocol

from ..text_utils import content_tokens


class PairScorer(Protocol):
    name: str

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        ...


class LexicalScorer:
    """Entailment proxy = share of the hypothesis's content words found in the premise.
    It cannot see negation or numbers, which is exactly why NLI should beat it."""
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


def resolve_device(device: str = "auto") -> str:
    import torch
    if device and device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class HFNLIScorer:
    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 16,
                 max_length: int = 512):
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise ImportError(
                "The NLI verifier needs torch and transformers. Install them with:\n"
                "    uv sync --extra nli\n"
                "or use the word-overlap baseline: --set verifier.scorer=lexical") from exc
        self.name = model_name
        self.batch_size = max(1, batch_size)
        self.max_length = max_length
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()
        self.entail_idx, self.contra_idx = self._label_indices(self.model.config)

    @staticmethod
    def _label_indices(config) -> tuple[int, int | None]:
        id2label = {int(k): str(v).lower() for k, v in (config.id2label or {}).items()}
        entail = next((i for i, lab in id2label.items() if lab.startswith("entail")), None)
        contra = next((i for i, lab in id2label.items() if lab.startswith("contradict")), None)
        if entail is None:
            raise ValueError(
                f"Could not find an 'entailment' label in the model's labels {id2label}. "
                "Use an NLI model whose config names its labels.")
        return entail, contra

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        import torch
        results: list[tuple[float, float]] = []
        for start in range(0, len(pairs), self.batch_size):
            batch = pairs[start:start + self.batch_size]
            premises = [p for p, _ in batch]
            hypotheses = [h for _, h in batch]
            try:   # truncate the premise, never the claim being checked
                enc = self.tokenizer(premises, hypotheses, truncation="only_first",
                                     max_length=self.max_length, padding=True, return_tensors="pt")
            except Exception:
                enc = self.tokenizer(premises, hypotheses, truncation=True,
                                     max_length=self.max_length, padding=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.inference_mode():
                probs = self.model(**enc).logits.float().softmax(dim=-1).cpu()
            for row in probs:
                contra = float(row[self.contra_idx]) if self.contra_idx is not None else 0.0
                results.append((float(row[self.entail_idx]), contra))
        return results


class MiniCheckScorer:
    """Optional. Install with:
        uv pip install "minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"
    model_name: roberta-large | deberta-v3-large | flan-t5-large | Bespoke-MiniCheck-7B
    MiniCheck returns P(supported); contradiction is reported as 0."""

    def __init__(self, model_name: str = "flan-t5-large", device: str = "auto",
                 cache_dir: str = "cache/minicheck"):
        try:
            from minicheck.minicheck import MiniCheck
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                'MiniCheck is not installed. Run: uv pip install '
                '"minicheck @ git+https://github.com/Liyan06/MiniCheck.git@main"') from exc
        dev = resolve_device(device)
        dev = "cuda:0" if dev == "cuda" else dev
        self.name = f"minicheck-{model_name}"
        self._mc = MiniCheck(model_name=model_name, device=dev, cache_dir=cache_dir)

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:  # pragma: no cover
        if not pairs:
            return []
        _, probs, _, _ = self._mc.score(docs=[p for p, _ in pairs], claims=[h for _, h in pairs])
        return [(float(p), 0.0) for p in probs]


class CachedScorer:
    def __init__(self, inner: PairScorer, cache_dir: str | Path):
        self.inner = inner
        self.name = inner.name
        path = Path(cache_dir)
        path.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path / "scores.sqlite"))
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, ent REAL, con REAL)")
        self.conn.commit()

    def _key(self, premise: str, hypothesis: str) -> str:
        blob = f"{self.name}\x00{premise}\x00{hypothesis}".encode("utf-8")
        return hashlib.sha1(blob).hexdigest()

    def score(self, pairs: list[tuple[str, str]]) -> list[tuple[float, float]]:
        keys = [self._key(p, h) for p, h in pairs]
        found: dict[str, tuple[float, float]] = {}
        unique = list(dict.fromkeys(keys))
        for i in range(0, len(unique), 500):
            chunk = unique[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for key, ent, con in self.conn.execute(
                    f"SELECT key, ent, con FROM scores WHERE key IN ({marks})", chunk):
                found[key] = (ent, con)
        missing_idx = [i for i, k in enumerate(keys) if k not in found]
        if missing_idx:
            todo: dict[str, tuple[str, str]] = {}
            for i in missing_idx:
                todo.setdefault(keys[i], pairs[i])
            todo_keys = list(todo)
            scores = self.inner.score([todo[k] for k in todo_keys])
            rows = [(k, s[0], s[1]) for k, s in zip(todo_keys, scores)]
            self.conn.executemany("INSERT OR REPLACE INTO scores VALUES (?, ?, ?)", rows)
            self.conn.commit()
            for k, s in zip(todo_keys, scores):
                found[k] = (float(s[0]), float(s[1]))
        return [found[k] for k in keys]


def build_scorer(cfg) -> PairScorer:
    """cfg: VerifierConfig."""
    kind = cfg.scorer.lower()
    if kind == "lexical":
        return LexicalScorer()
    if kind == "nli":
        scorer = HFNLIScorer(cfg.model, cfg.device, cfg.batch_size, cfg.max_length)
    elif kind == "minicheck":
        model = cfg.model if "/" not in cfg.model else "flan-t5-large"
        scorer = MiniCheckScorer(model, cfg.device)
    else:
        raise ValueError(f"Unknown verifier.scorer '{cfg.scorer}' (use nli, lexical or minicheck)")
    return CachedScorer(scorer, cfg.cache_dir) if cfg.cache else scorer
