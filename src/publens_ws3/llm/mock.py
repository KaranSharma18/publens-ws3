"""A deterministic offline 'LLM' for tests, smoke runs and demos without an API key.

It answers by copying the sentence from each abstract that best matches the question and
citing that abstract, so its output is (mostly) supported by construction. Optional injected
errors exercise the checks:
    bad_pmid   - one sentence also cites a PMID that was not given      (Check 1 must drop it)
    overclaim  - one sentence claims far more than any abstract says    (Check 2 must flag it)
    uncited    - one sentence has no citation                           (flagged as uncited)
Set them with:  --set llm.provider=mock --set 'llm.extra_body={"mock_inject": ["bad_pmid"]}'
"""
from __future__ import annotations

import json
import re

from ..text_utils import content_tokens, split_sentences
from .base import LLMResponse

_EVIDENCE_RE = re.compile(
    r"\[PMID (\d+)\](?: \((\d{4})\))? (.*?)\n(.*?)(?=\n\n\[PMID |\Z)", re.DOTALL)
_LABEL_RE = re.compile(r"^(?:[A-Z][A-Z /&-]{2,40}):\s*")
FAKE_PMID = "99999999"


class MockLLM:
    def __init__(self, inject: list[str] | None = None, max_sentences: int = 4):
        self.inject = list(inject or [])
        self.max_sentences = max_sentences
        self.calls = 0

    @property
    def name(self) -> str:
        return "mock-llm"

    # -- helpers -----------------------------------------------------------------------
    @staticmethod
    def _best_sentence(abstract: str, question_tokens: set[str]) -> tuple[str, float]:
        sentences = split_sentences(abstract)
        best, best_score = "", 0.0
        for i, raw in enumerate(sentences):
            is_conclusion = bool(re.match(r"^CONCLUSIONS?:", raw))
            sent = _LABEL_RE.sub("", raw).strip()
            toks = set(content_tokens(sent))
            if not toks:
                continue
            overlap = len(toks & question_tokens) / max(1, len(question_tokens))
            if overlap == 0:
                continue
            score = overlap + (0.3 if is_conclusion else 0.0) + 0.01 * i / max(1, len(sentences))
            if score > best_score:
                best, best_score = sent, score
        return best, best_score

    def _generate(self, user: str) -> dict:
        q = re.search(r"Question:\s*(.+)", user)
        question = q.group(1).strip() if q else ""
        qtoks = set(content_tokens(question))
        evidence = _EVIDENCE_RE.findall(user.split("Abstracts:", 1)[-1])
        sentences = []
        for pmid, _year, _title, abstract in evidence:
            sent, score = self._best_sentence(abstract.strip(), qtoks)
            if sent and score > 0.05:
                sentences.append({"text": sent, "pmids": [pmid]})
            if len(sentences) >= self.max_sentences:
                break
        if not sentences:
            return {"answerable": False, "notes_disagreement": False,
                    "sentences": [{"text": "The retrieved abstracts do not answer this question.",
                                   "pmids": []}]}
        first = sentences[0]["pmids"][0]
        if "bad_pmid" in self.inject:
            sentences[0]["pmids"] = sentences[0]["pmids"] + [FAKE_PMID]
        if "overclaim" in self.inject:
            sentences.append({"text": "This treatment cures every patient and completely "
                                      "eliminates the disease worldwide.", "pmids": [first]})
        if "uncited" in self.inject:
            sentences.append({"text": "More research is needed to confirm these findings.",
                              "pmids": []})
        return {"answerable": True, "notes_disagreement": False, "sentences": sentences}

    @staticmethod
    def _repair(user: str) -> dict:
        kept = []
        for line in user.splitlines():
            m = re.match(r"\s*\d+\.\s+(.*)\s\[([^\]]*)\]\s*(<-- UNSUPPORTED)?\s*$", line)
            if m and not m.group(3):
                pmids = [p.strip() for p in m.group(2).split(",") if p.strip().isdigit()]
                kept.append({"text": m.group(1).strip(), "pmids": pmids})
        if not kept:
            return {"answerable": False, "notes_disagreement": False,
                    "sentences": [{"text": "The retrieved abstracts do not answer this question.",
                                   "pmids": []}]}
        return {"answerable": True, "notes_disagreement": False, "sentences": kept}

    @staticmethod
    def _perturb(user: str) -> dict:
        m = re.search(r"Sentence:\s*(.+)", user, re.DOTALL)
        s = m.group(1).strip() if m else ""
        swaps = [("increased", "decreased"), ("reduced", "increased"), ("lower", "higher"),
                 ("higher", "lower"), ("improved", "worsened"), ("associated with", "not associated with")]
        contradiction = s
        for a, b in swaps:
            if a in s:
                contradiction = s.replace(a, b, 1)
                break
        else:
            contradiction = "It is not true that " + s[:1].lower() + s[1:]
        return {"paraphrase": "In other words, " + s[:1].lower() + s[1:],
                "contradiction": contradiction}

    @staticmethod
    def _judge(user: str) -> dict:
        """Offline stand-in for the LLM judge: supported if most of the claim's content words
        appear in the evidence (the same idea as the lexical scorer)."""
        m = re.search(r"EVIDENCE:\n(.*?)\n\nCLAIM:\n(.*?)\n\nReturn ONLY", user, re.DOTALL)
        if not m:
            return {"verdict": "not_supported", "reason": "mock: could not read the prompt"}
        evidence, claim = set(content_tokens(m.group(1))), set(content_tokens(m.group(2)))
        share = len(claim & evidence) / len(claim) if claim else 0.0
        verdict = "supported" if share >= 0.6 else "not_supported"
        return {"verdict": verdict, "reason": f"mock: {share:.0%} of claim words in evidence"}

    # -- public API --------------------------------------------------------------------
    def complete(self, messages: list[dict], **params) -> LLMResponse:
        self.calls += 1
        user_msgs = [m["content"] for m in messages if m.get("role") == "user"]
        last = user_msgs[-1] if user_msgs else ""
        first = user_msgs[0] if user_msgs else ""
        if first.startswith("You compare a system's answer"):
            return LLMResponse(json.dumps({"agreement": "partially_agrees", "system_yesno": "yes",
                                           "correct_points": ["mock"], "missing_points": [],
                                           "wrong_points": [], "reason": "mock grade"}), self.name)
        if first.startswith("You check whether a claim"):
            return LLMResponse(json.dumps(self._judge(first)), self.name)
        if first.startswith("You help test a fact-checking model"):
            return LLMResponse(json.dumps(self._perturb(first)), self.name)
        if "UNSUPPORTED" in last:
            obj = self._repair(last)
        else:
            obj = self._generate(first)
        if "Return ONLY a JSON object" in first:
            text = json.dumps(obj, indent=2)
        else:
            parts = []
            for s in obj["sentences"]:
                cites = ", ".join(f"PMID {p}" for p in s["pmids"])
                parts.append(s["text"].rstrip(".") + "." + (f" [{cites}]" if cites else ""))
            text = " ".join(parts)
        return LLMResponse(text=text, model=self.name, usage={"total_tokens": 0})
