"""Prompt templates. Bump PROMPT_VERSION (and generation.prompt_version) whenever wording
changes, so results files record which prompt produced them."""
from __future__ import annotations

from .schemas import Hit

PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You are a careful biomedical evidence summarizer. You answer questions using only the "
    "PubMed abstracts you are given, and you cite them precisely."
)

_RULES = """Rules:
1. Write {min_s}-{max_s} sentences that directly answer the question.
2. Use ONLY the abstracts below. Do not use outside knowledge.
3. Every sentence must cite at least one abstract that supports it, by PMID.
4. Cite only PMIDs that appear in the list below. Never invent a PMID.
5. Each sentence must be fully supported by the abstract(s) it cites: keep the populations,
   outcomes, numbers and hedging ("associated with", "may") exactly as the abstracts report them.
   Do not generalize beyond what they say.
6. If the abstracts disagree, say so explicitly and cite both sides.
7. If the abstracts do not contain enough information to answer, say so in one sentence
   (with no citations) instead of guessing."""

_JSON_FORMAT = """Return ONLY a JSON object, with no text before or after it, in exactly this shape:
{{
  "answerable": true,
  "notes_disagreement": false,
  "sentences": [
    {{"text": "<one sentence, without citation markers>", "pmids": ["<PMID>", "<PMID>"]}}
  ]
}}
Set "answerable" to false if the abstracts do not answer the question (then give one sentence
with an empty "pmids" list). Set "notes_disagreement" to true if your answer says that studies
disagree."""

_TEXT_FORMAT = """Write plain sentences. End EVERY sentence with its citations in square brackets,
like this: [PMID 12345] or [PMID 12345, PMID 67890]. Do not use bullet points or headings."""


def truncate_abstract(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    last_stop = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    if last_stop > max_chars * 0.6:
        cut = cut[: last_stop + 1]
    return cut.rstrip() + " [...]"


def format_evidence(hits: list[Hit], max_chars: int) -> str:
    blocks = []
    for h in hits:
        year = f" ({h.year})" if h.year else ""
        title = h.title.strip() or "(no title)"
        abstract = truncate_abstract(h.abstract.strip(), max_chars) or "(no abstract available)"
        blocks.append(f"[PMID {h.pmid}]{year} {title}\n{abstract}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit], output_format: str = "json",
                   min_sentences: int = 3, max_sentences: int = 6,
                   max_abstract_chars: int = 2500) -> list[dict]:
    rules = _RULES.format(min_s=min_sentences, max_s=max_sentences)
    fmt = _JSON_FORMAT if output_format == "json" else _TEXT_FORMAT
    allowed = ", ".join(h.pmid for h in hits)
    user = (
        f"Question: {question.strip()}\n\n"
        f"{rules}\n\n{fmt}\n\n"
        f"Allowed PMIDs: {allowed}\n\n"
        f"Abstracts:\n\n{format_evidence(hits, max_abstract_chars)}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def build_retry_message(output_format: str) -> dict:
    if output_format == "json":
        text = ("Your previous reply could not be parsed. Reply again with ONLY the JSON object "
                "in the required shape, and nothing else.")
    else:
        text = ("Your previous reply could not be parsed. Reply again with plain sentences, each "
                "ending with citations like [PMID 12345].")
    return {"role": "user", "content": text}


_REPAIR = """Some sentences in your previous answer are NOT supported by the abstracts they cite
(checked automatically). Rewrite the answer:
- Keep supported sentences unchanged.
- For each flagged sentence, either rewrite it so the cited abstract(s) fully support it, cite a
  different abstract that does support it, or delete it.
- Follow all the original rules.

Previous answer (flagged sentences are marked UNSUPPORTED):
{previous}"""


def build_repair_messages(question: str, hits: list[Hit], previous: list[dict],
                          previous_raw: str = "", output_format: str = "json",
                          min_sentences: int = 3, max_sentences: int = 6,
                          max_abstract_chars: int = 2500) -> list[dict]:
    """previous: [{"text", "pmids", "supported"}] from the first pass;
    previous_raw: the model's first-pass reply (kept as the assistant turn)."""
    lines = []
    for i, s in enumerate(previous, 1):
        flag = "" if s.get("supported") else "  <-- UNSUPPORTED"
        cites = ", ".join(s.get("pmids") or []) or "no citation"
        lines.append(f"{i}. {s['text']} [{cites}]{flag}")
    messages = build_messages(question, hits, output_format, min_sentences, max_sentences,
                              max_abstract_chars)
    if previous_raw:
        messages.append({"role": "assistant", "content": previous_raw})
    messages.append({"role": "user", "content": _REPAIR.format(previous="\n".join(lines))})
    return messages


_PERTURB = """You help test a fact-checking model. Given a sentence from a biomedical abstract,
write two new sentences:
1. "paraphrase": the same meaning in different words (must stay fully true to the original).
2. "contradiction": a sentence on the same topic that the original CONTRADICTS (for example,
   reverse the direction of an effect or change a key number), written in the same style.
Return ONLY JSON: {{"paraphrase": "...", "contradiction": "..."}}

Sentence: {snippet}"""


def build_perturb_messages(snippet: str) -> list[dict]:
    return [{"role": "user", "content": _PERTURB.format(snippet=snippet.strip())}]
