"""Data shapes shared across WS3 (and the contract with WS2 and WS4).

WS2 -> WS3 : list of Hit           (what search() returns)
WS3 -> WS4 : OverviewResult.to_dict()  (what overview() returns)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


def _to_int(value: Any) -> int | None:
    try:
        return int(str(value)[:4]) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


@dataclass
class Hit:
    """One retrieved article. Matches the search() contract in the team plan."""
    pmid: str
    title: str = ""
    abstract: str = ""
    year: int | None = None
    score: float | None = None
    rank: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> "Hit":
        if isinstance(d, Hit):
            return d
        pmid = d.get("pmid") or d.get("id") or d.get("docid") or d.get("_id")
        if pmid is None:
            raise ValueError(f"Hit has no pmid: {d}")
        score = d.get("score")
        return cls(
            pmid=str(pmid).strip(),
            title=(d.get("title") or "").strip(),
            abstract=(d.get("abstract") or d.get("text") or d.get("contents") or "").strip(),
            year=_to_int(d.get("year")),
            score=float(score) if score is not None else None,
            rank=d.get("rank"),
        )

    def to_dict(self) -> dict:
        return {"pmid": self.pmid, "title": self.title, "abstract": self.abstract,
                "year": self.year, "score": self.score, "rank": self.rank}

    @property
    def text(self) -> str:
        """Title + abstract, the premise text used when the whole article is needed."""
        if self.title and self.abstract:
            sep = "" if self.title.rstrip().endswith((".", "?", "!")) else "."
            return f"{self.title.rstrip()}{sep} {self.abstract}"
        return self.title or self.abstract


@dataclass
class ParsedSentence:
    """A sentence as the LLM wrote it, before verification."""
    text: str                      # sentence with citation markers removed
    raw_pmids: list[str]           # every PMID the LLM cited (before Check 1)


@dataclass
class CitationVerdict:
    """Check 2 result for one (sentence, cited abstract) pair."""
    pmid: str
    entailment: float              # max entailment probability over premise windows
    contradiction: float           # max contradiction probability over premise windows
    label: str                     # entailed | contradicted | not_entailed
    best_window: str = ""          # premise text that gave the max entailment
    reason: str = ""               # the LLM judge's one-line explanation

    def to_dict(self) -> dict:
        return {"pmid": self.pmid, "entailment": round(self.entailment, 4),
                "contradiction": round(self.contradiction, 4), "label": self.label,
                "best_window": self.best_window, "reason": self.reason}


@dataclass
class SentenceResult:
    index: int
    text: str
    pmids: list[str]                       # citations that passed Check 1
    raw_pmids: list[str]                   # citations as written by the LLM
    dropped_pmids: list[str]               # failed Check 1 (not among the given abstracts)
    details: dict[str, CitationVerdict] = field(default_factory=dict)
    supported: bool = False
    support_mode: str = "none"             # single | combined | none | uncited | abstention
    combined_entailment: float | None = None
    combined_reason: str = ""
    contradicted: bool = False

    @property
    def verdicts(self) -> dict[str, float]:
        """pmid -> entailment score (the field WS4's UI reads)."""
        return {p: round(v.entailment, 4) for p, v in self.details.items()}

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "text": self.text,
            "pmids": self.pmids,
            "verdicts": self.verdicts,
            "supported": self.supported,
            "support_mode": self.support_mode,
            "contradicted": self.contradicted,
            "raw_pmids": self.raw_pmids,
            "dropped_pmids": self.dropped_pmids,
            "combined_entailment": None if self.combined_entailment is None
            else round(self.combined_entailment, 4),
            "combined_reason": self.combined_reason,
            "details": {p: v.to_dict() for p, v in self.details.items()},
        }


@dataclass
class OverviewResult:
    question: str
    sentences: list[SentenceResult]
    answerable: bool = True
    notes_disagreement: bool = False
    given_pmids: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)   # the abstracts shown to the LLM
    raw_output: str = ""
    meta: dict = field(default_factory=dict)
    qid: str | None = None

    @property
    def dropped_pmids(self) -> list[str]:
        seen: list[str] = []
        for s in self.sentences:
            for p in s.dropped_pmids:
                if p not in seen:
                    seen.append(p)
        return seen

    @property
    def support_rate(self) -> float | None:
        scored = [s for s in self.sentences if s.support_mode != "abstention"]
        if not scored:
            return None
        return sum(s.supported for s in scored) / len(scored)

    def to_dict(self) -> dict:
        """The WS3 -> WS4 contract. Core keys: question, sentences[text, pmids, verdicts,
        supported], dropped_pmids. Everything else is extra detail for evaluation."""
        return {
            "qid": self.qid,
            "question": self.question,
            "answerable": self.answerable,
            "notes_disagreement": self.notes_disagreement,
            "sentences": [s.to_dict() for s in self.sentences],
            "dropped_pmids": self.dropped_pmids,
            "given_pmids": self.given_pmids,
            "support_rate": None if self.support_rate is None else round(self.support_rate, 4),
            "evidence": self.evidence,
            "raw_output": self.raw_output,
            "meta": self.meta,
        }
