"""Model plumbing shared by the retrieval stages: device and thread setup, and loading the
MedCPT models from the local Hugging Face cache (downloaded once, then no network needed)."""
from __future__ import annotations

import contextlib
import os
import threading
from pathlib import Path

# torch and faiss each bundle an OpenMP runtime on Windows; without this flag loading both in one
# process can abort with "OMP: Error #15".
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402

_LOCK = threading.Lock()
_MODELS: dict[tuple, tuple] = {}
_THREADS_SET = False


class ModelMissingError(RuntimeError):
    pass


def configure_threads(threads: int = 0) -> int:
    """Use every logical core by default: on the dev laptop (6 cores / 12 threads) this made the
    cross-encoder 50% faster than PyTorch's default of one thread per physical core."""
    global _THREADS_SET
    n = threads or os.cpu_count() or 4
    if not _THREADS_SET:
        torch.set_num_threads(n)
        _THREADS_SET = True
    return torch.get_num_threads()


def resolve_device(name: str = "auto") -> torch.device:
    if not name or name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available (set retrieval.device = 'cpu')")
    return device


def _has_weights(path: str | Path) -> bool:
    return any((Path(path) / f).exists() for f in ("model.safetensors", "pytorch_model.bin"))


def local_model_path(repo_id: str, download: bool = True) -> str:
    """Folder of the model in the local Hugging Face cache. Downloads it the first time
    (safetensors when the repo has them, else pytorch_model.bin)."""
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    if Path(repo_id).is_dir():
        return repo_id
    cached = try_to_load_from_cache(repo_id, "config.json")   # no network, no progress bar
    if isinstance(cached, str) and _has_weights(Path(cached).parent):
        return str(Path(cached).parent)
    if not download:
        raise ModelMissingError(f"{repo_id} is not downloaded yet. Run: uv run publens models")
    path = snapshot_download(repo_id, allow_patterns=["*.json", "*.txt", "*.safetensors"])
    if not _has_weights(path):
        path = snapshot_download(repo_id, allow_patterns=["*.json", "*.txt", "*.bin"])
    return path


def model_is_cached(repo_id: str) -> bool:
    try:
        local_model_path(repo_id, download=False)
        return True
    except Exception:
        return False


def load_model(repo_id: str, kind: str, device: torch.device):
    """(tokenizer, model) for kind 'encoder' or 'cross', loaded once per process."""
    key = (repo_id, kind, str(device))
    with _LOCK:
        if key not in _MODELS:
            from transformers import (AutoModel, AutoModelForSequenceClassification,
                                      AutoTokenizer)
            try:                                   # no "Loading weights" bars in the terminal
                from transformers.utils import logging as hf_logging
                hf_logging.disable_progress_bar()
            except Exception:
                pass
            path = local_model_path(repo_id)
            tokenizer = AutoTokenizer.from_pretrained(path)
            cls = AutoModelForSequenceClassification if kind == "cross" else AutoModel
            model = cls.from_pretrained(path).float().to(device).eval()
            _MODELS[key] = (tokenizer, model)
        return _MODELS[key]


def inference(device: torch.device, precision: str = "fp32"):
    """no-grad inference, optionally with bfloat16 autocast (weights stay fp32)."""
    stack = contextlib.ExitStack()
    stack.enter_context(torch.inference_mode())
    if precision == "bf16":
        stack.enter_context(torch.autocast(device.type, dtype=torch.bfloat16))
    return stack
