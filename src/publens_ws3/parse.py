"""Turn the LLM's reply into sentences with cited PMIDs (Step 3 of WS3)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .schemas import ParsedSentence
from .text_utils import extract_pmids, normalize_pmid, split_sentences, strip_citations

_ABSTAIN_RE = re.compile(
    r"\b(do(?:es)? not (?:contain|provide|answer|address)|insufficient (?:evidence|information)|"
    r"not enough (?:evidence|information)|cannot be answered|no (?:relevant )?(?:evidence|information))\b",
    re.IGNORECASE,
)
_DISAGREE_RE = re.compile(
    r"\b(conflicting|inconsistent|mixed (?:results|evidence|findings)|disagree|contradict\w*|"
    r"in contrast|whereas|other stud(?:y|ies) (?:found|reported|showed) no)\b",
    re.IGNORECASE,
)


@dataclass
class ParsedOutput:
    sentences: list[ParsedSentence] = field(default_factory=list)
    answerable: bool = True
    notes_disagreement: bool = False
    mode: str = "empty"            # json | text | text_fallback | empty
    error: str | None = None


def _as_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    if value is None:
        return default
    return bool(value)


def extract_json_object(raw: str) -> dict | None:
    """Find and parse the JSON object in a reply (tolerates ```json fences, chatter around
    the object, and trailing commas)."""
    if not raw:
        return None
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    candidate = text[start:end + 1]
    for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
        try:
            obj = json.loads(attempt)
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            continue
    return None


def _collect_pmids(listed, text: str) -> list[str]:
    if isinstance(listed, (str, int)):
        listed = [listed]
    pmids: list[str] = []
    for p in list(listed or []) + extract_pmids(text):
        n = normalize_pmid(p)
        if n and n not in pmids:
            pmids.append(n)
    return pmids


def parse_json_output(raw: str) -> ParsedOutput | None:
    obj = extract_json_object(raw)
    if obj is None or not isinstance(obj.get("sentences"), list):
        return None
    sentences: list[ParsedSentence] = []
    for item in obj["sentences"]:
        if isinstance(item, str):
            text, listed = item, []
        elif isinstance(item, dict):
            text = str(item.get("text") or item.get("sentence") or "")
            listed = item.get("pmids") or item.get("citations") or item.get("pmid") or []
        else:
            continue
        clean = strip_citations(text)
        if clean:
            sentences.append(ParsedSentence(text=clean, raw_pmids=_collect_pmids(listed, text)))
    answerable = _as_bool(obj.get("answerable"), True)
    disagreement = _as_bool(obj.get("notes_disagreement"), False)
    if not disagreement:
        disagreement = any(_DISAGREE_RE.search(s.text) for s in sentences)
    return ParsedOutput(sentences, answerable, disagreement, "json")


def parse_text_output(raw: str) -> ParsedOutput:
    sentences = []
    for s in split_sentences(raw or ""):
        clean = strip_citations(s)
        if clean and re.search(r"[A-Za-z]", clean):
            sentences.append(ParsedSentence(text=clean, raw_pmids=extract_pmids(s)))
    answerable = True
    if sentences and all(not s.raw_pmids for s in sentences) and _ABSTAIN_RE.search(raw or ""):
        answerable = False
    disagreement = any(_DISAGREE_RE.search(s.text) for s in sentences)
    return ParsedOutput(sentences, answerable, disagreement, "text" if sentences else "empty")


def parse_output(raw: str, output_format: str = "json") -> ParsedOutput:
    """Parse with the requested format, falling back to plain-text parsing."""
    if output_format == "json":
        parsed = parse_json_output(raw)
        if parsed is not None and (parsed.sentences or not parsed.answerable):
            return parsed
        fallback = parse_text_output(raw)
        # A JSON-looking reply that failed to parse should not be split into garbage sentences.
        if fallback.sentences and "{" not in (raw or ""):
            fallback.mode = "text_fallback"
            return fallback
        return ParsedOutput(mode="empty", error="could not parse JSON output")
    return parse_text_output(raw)
