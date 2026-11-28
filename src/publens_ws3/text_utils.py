"""Text helpers: sentence splitting, citation parsing, tokenizing.

No NLTK download needed: the splitter below is rule-based and tuned for
biomedical abstracts (abbreviations like "et al.", "vs.", decimals like "2.5",
p-values, and LLM-style citation tags such as "[PMID 12345]").
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Citations
# ---------------------------------------------------------------------------
# One PMID token inside a citation group: "PMID 12345", "PMID:12345", "PMIDs 1, 2" or a bare
# 5-9 digit number. Bare short numbers ("[1]") are NOT treated as PMIDs.
_PMID_TOKEN = r"(?:PMIDs?\s*[:#]?\s*\d{1,9}|\d{5,9})"
_GROUP_RE = re.compile(
    r"[\[(]\s*" + _PMID_TOKEN + r"(?:\s*(?:[,;]|and|&)\s*" + _PMID_TOKEN + r")*\s*[\])]",
    re.IGNORECASE,
)
_BARE_PMID_RE = re.compile(r"\bPMIDs?\s*[:#]?\s*(\d{1,9})\b", re.IGNORECASE)
_DIGITS_RE = re.compile(r"\d{1,9}")


def extract_pmids(text: str) -> list[str]:
    """All PMIDs cited in text, in order of appearance, without duplicates."""
    found: list[str] = []
    for group in _GROUP_RE.finditer(text):
        for num in _DIGITS_RE.findall(group.group(0)):
            if num not in found:
                found.append(num)
    stripped = _GROUP_RE.sub(" ", text)
    for num in _BARE_PMID_RE.findall(stripped):
        if num not in found:
            found.append(num)
    return found


def strip_citations(text: str) -> str:
    """Remove citation markers and tidy the spacing they leave behind."""
    out = _GROUP_RE.sub("", text)
    out = re.sub(r"\(\s*(?:see\s+)?PMIDs?\s*[:#]?\s*\d{1,9}(?:\s*[,;]\s*\d{1,9})*\s*\)", "", out,
                 flags=re.IGNORECASE)
    out = _BARE_PMID_RE.sub("", out)
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"\(\s*\)|\[\s*\]", "", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


def normalize_pmid(value) -> str | None:
    """'PMID: 12345' / 12345 / ' 12345 ' -> '12345'; None if no digits."""
    if value is None:
        return None
    m = re.search(r"\d{1,9}", str(value))
    return m.group(0) if m else None


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------
# Tokens that end with a period but do not end a sentence. Kept deliberately short:
# words like "no." or "etc." often DO end sentences in abstracts and LLM answers.
_ABBREVIATIONS = {
    "e.g", "i.e", "al", "et al", "vs", "fig", "figs", "dr", "mr", "mrs", "ms", "approx", "ca",
    "cf", "resp", "ref", "refs", "vol", "pp", "eq", "eqs", "inc", "ltd", "jr", "sr", "st",
    "spp", "sp", "u.s", "u.k", "viz", "incl", "excl", "dept", "univ", "avg",
}
_BOUNDARY_RE = re.compile(r"([.!?]+)([\"'”’)\]]*)(\s+)")
_LEADING_CITES_RE = re.compile(r"^\s*((?:" + _GROUP_RE.pattern + r"\s*[.,;]?\s*)+)", re.IGNORECASE)
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+")


def _is_abbreviation(before: str) -> bool:
    words = before.rstrip().split()
    if not words:
        return False
    last = words[-1].lower().strip("([{\"'")
    last2 = " ".join(w.lower() for w in words[-2:]) if len(words) >= 2 else last
    return last in _ABBREVIATIONS or last2 in _ABBREVIATIONS


def _split_block(block: str) -> list[str]:
    sentences: list[str] = []
    start = 0
    for m in _BOUNDARY_RE.finditer(block):
        end = m.end(2)
        nxt = block[m.end():m.end() + 1]
        if not nxt:
            continue
        if not (nxt.isupper() or nxt.isdigit() or nxt in "[(\"'“"):
            continue
        before = block[start:m.start(1)]
        if m.group(1) == "." and _is_abbreviation(before):
            continue
        sentences.append(block[start:end].strip())
        start = m.end()
    tail = block[start:].strip()
    if tail:
        sentences.append(tail)
    return [s for s in sentences if s]


def split_sentences(text: str) -> list[str]:
    """Split text into sentences; citation groups that follow a period stay with the
    sentence before them ("... risk. [PMID 1] Next ..." -> "... risk. [PMID 1]")."""
    if not text or not text.strip():
        return []
    blocks = [b for b in re.split(r"\n\s*\n|\n(?=\s*(?:[-*•]|\d{1,2}[.)])\s)|\n", text) if b.strip()]
    pieces: list[str] = []
    for block in blocks:
        block = _BULLET_RE.sub("", block.strip())
        pieces.extend(_split_block(block))

    merged: list[str] = []
    for piece in pieces:
        m = _LEADING_CITES_RE.match(piece)
        if m and merged:
            merged[-1] = (merged[-1] + " " + m.group(1).strip()).strip()
            rest = piece[m.end():].strip()
            if rest:
                merged.append(rest)
        elif merged and _GROUP_RE.fullmatch(piece.strip().rstrip(".")):
            merged[-1] = merged[-1] + " " + piece.strip()
        else:
            merged.append(piece)
    return [s for s in merged if s.strip()]


# ---------------------------------------------------------------------------
# Tokens, stopwords, keywords
# ---------------------------------------------------------------------------
STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "of", "in", "on", "at", "to", "for",
    "from", "by", "with", "without", "about", "as", "into", "than", "that", "this", "these",
    "those", "there", "their", "its", "it", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "done", "has", "have", "had", "can", "could", "should", "would", "will",
    "may", "might", "must", "shall", "not", "no", "nor", "so", "such", "also", "only", "both",
    "each", "other", "some", "any", "all", "more", "most", "less", "very", "which", "what",
    "who", "whom", "whose", "when", "where", "why", "how", "i", "my", "me", "we", "our", "you",
    "your", "he", "she", "they", "them", "his", "her", "us", "after", "before", "during",
    "between", "among", "over", "under", "again", "further", "while", "per", "via", "vs",
    "within", "however", "although", "therefore", "thus", "whether", "versus",
}
# Words common in lay questions that hurt keyword search.
QUESTION_FILLERS = {
    "taking", "take", "takes", "getting", "get", "gets", "chance", "chances", "lower", "really",
    "people", "person", "someone", "help", "helpful", "good", "bad", "best", "work", "works",
    "effective", "effect", "affect", "safe", "reduce", "increase", "risk", "cause", "causes",
    "lead", "leads", "use", "using", "used",
}


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)*", text.lower())


def light_stem(token: str) -> str:
    for suffix in ("ations", "ation", "ings", "ing", "edly", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def content_tokens(text: str) -> list[str]:
    return [light_stem(t) for t in tokenize(text) if t not in STOPWORDS and len(t) > 1]


def question_to_keywords(question: str, keep_risk_words: bool = True) -> str:
    """Rough keyword form of a natural-language question (the 'keyword variant' for PubMed)."""
    drop = STOPWORDS | (QUESTION_FILLERS - ({"risk", "reduce", "increase"} if keep_risk_words else set()))
    words = [w for w in tokenize(question) if w not in drop and len(w) > 1]
    return " ".join(dict.fromkeys(words))
