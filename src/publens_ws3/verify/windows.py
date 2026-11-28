"""Premise candidates for NLI: short windows of the abstract instead of the whole thing.

NLI models are trained on short premises and lose accuracy on long ones, and a claim is
usually backed by one part of an abstract. So each cited abstract becomes several premises
(title, sliding windows of N sentences, optionally the full text) and the verifier keeps the
best score. This is the sentence-level "max over premises" idea used by SummaC-style checkers.
"""
from __future__ import annotations

from ..schemas import Hit
from ..text_utils import split_sentences


def premise_candidates(hit: Hit, window_size: int = 3, stride: int = 1,
                       include_title: bool = True, include_full_abstract: bool = True,
                       title_in_windows: bool = True) -> list[str]:
    title = (hit.title or "").strip()
    sentences = split_sentences(hit.abstract or "")
    prefix = ""
    if title_in_windows and title:
        prefix = title if title.endswith((".", "?", "!")) else title + "."
        prefix += " "

    candidates: list[str] = []
    if include_title and title:
        candidates.append(title)
    window_size = max(1, window_size)
    stride = max(1, stride)
    if sentences:
        if len(sentences) <= window_size:
            candidates.append(prefix + " ".join(sentences))
        else:
            for start in range(0, len(sentences) - window_size + 1, stride):
                candidates.append(prefix + " ".join(sentences[start:start + window_size]))
            tail = prefix + " ".join(sentences[-window_size:])
            if tail not in candidates:
                candidates.append(tail)
        if include_full_abstract and len(sentences) > window_size:
            candidates.append(hit.text)
    if not candidates and title:
        candidates.append(title)
    return list(dict.fromkeys(c for c in candidates if c.strip()))
