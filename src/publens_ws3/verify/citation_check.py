"""Check 1: every cited PMID must be one of the abstracts the LLM was given."""
from __future__ import annotations

from collections.abc import Iterable

from ..text_utils import normalize_pmid


def check_citations(raw_pmids: Iterable, given_pmids: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return (valid, dropped), each de-duplicated and in citation order."""
    given = {str(p) for p in given_pmids}
    valid: list[str] = []
    dropped: list[str] = []
    for p in raw_pmids:
        pmid = normalize_pmid(p)
        if not pmid:
            continue
        target = valid if pmid in given else dropped
        if pmid not in target:
            target.append(pmid)
    return valid, dropped
