"""PubMed E-utilities for the product: richer article records for corpus building, and the
live "PubMed side by side" comparison.

Reuses WS3's PubMedClient for HTTP, rate limiting (3 req/s, 10 with NCBI_API_KEY) and retries;
adds a parser that keeps authors, DOI, MeSH, publication types and the labelled sections of
structured abstracts. Everything fetched is cached on disk, so the demo also works offline.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from publens_ws3.data.pubmed import PubMedClient


def _text(el) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def parse_articles(xml: bytes | str) -> list[dict]:
    """EFetch PubmedArticleSet XML -> corpus-ready records."""
    root = ET.fromstring(xml)
    records = []
    for art in root.iter("PubmedArticle"):
        cit = art.find("MedlineCitation")
        if cit is None:
            continue
        article = cit.find("Article")
        if article is None:
            continue
        pmid = _text(cit.find("PMID"))
        sections = []
        for ab in article.findall("Abstract/AbstractText"):
            body = _text(ab)
            if body:
                label = (ab.get("Label") or "").strip()
                sections.append({"label": label.title() if label.isupper() else label,
                                 "text": body})
        year = None
        pub = article.find("Journal/JournalIssue/PubDate")
        if pub is not None:
            y = _text(pub.find("Year")) or _text(pub.find("MedlineDate"))[:4]
            year = int(y) if y[:4].isdigit() else None
        if year is None:
            y = _text(article.find("ArticleDate/Year"))
            year = int(y) if y.isdigit() else None
        authors = []
        for au in article.findall("AuthorList/Author"):
            collective = _text(au.find("CollectiveName"))
            if collective:
                authors.append(collective)
                continue
            last, initials = _text(au.find("LastName")), _text(au.find("Initials"))
            if last:
                authors.append(f"{last} {initials}".strip())
        doi = ""
        for aid in art.findall("PubmedData/ArticleIdList/ArticleId"):
            if aid.get("IdType") == "doi":
                doi = _text(aid)
        if not doi:
            for loc in article.findall("ELocationID"):
                if loc.get("EIdType") == "doi":
                    doi = _text(loc)
        records.append({
            "doc_id": pmid,
            "title": _text(article.find("ArticleTitle")),
            "text": " ".join(s["text"] for s in sections),
            "year": year,
            "journal": _text(article.find("Journal/Title")),
            "journal_abbrev": _text(article.find("Journal/ISOAbbreviation")),
            "authors": authors,
            "doi": doi,
            "publication_types": [_text(p) for p in
                                  article.findall("PublicationTypeList/PublicationType")],
            "mesh": [_text(d) for d in cit.findall("MeshHeadingList/MeshHeading/DescriptorName")],
            "sections": sections if any(s["label"] for s in sections) else [],
        })
    return records


class PubMed(PubMedClient):
    """PubMedClient with the rich parser and its own cache folder."""

    def __init__(self, cache_dir: str | Path, api_key: str | None = None,
                 requests_per_second: float | None = None, tool: str = "publens"):
        api_key = api_key if api_key is not None else (os.environ.get("NCBI_API_KEY") or None)
        rps = requests_per_second or (9.0 if api_key else 2.8)
        super().__init__(cache_dir=cache_dir, api_key=api_key, tool=tool, requests_per_second=rps)
        self.live_dir = Path(cache_dir) / "live"
        self.live_dir.mkdir(parents=True, exist_ok=True)

    def efetch(self, pmids: list[str], batch_size: int = 200, progress=None) -> dict[str, dict]:
        ids = list(dict.fromkeys(str(p) for p in pmids if str(p).strip()))
        found = self.cached(ids)
        missing = [p for p in ids if p not in found]
        for i in range(0, len(missing), batch_size):
            chunk = missing[i:i + batch_size]
            resp = self._call("efetch.fcgi", method="POST", db="pubmed", id=",".join(chunk),
                              retmode="xml")
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            rows = []
            for rec in parse_articles(resp.content):
                found[rec["doc_id"]] = rec
                rows.append((rec["doc_id"], json.dumps(rec, ensure_ascii=False), now))
            self.db.executemany("INSERT OR REPLACE INTO articles VALUES (?, ?, ?)", rows)
            self.db.commit()
            if progress:
                progress(min(i + batch_size, len(missing)), len(missing))
        return found

    # -- live comparison -----------------------------------------------------------------
    def best_match(self, term: str, retmax: int = 10, use_cache: bool = True) -> dict:
        """PubMed's own ranking (Best Match) for a query, as the public website shows it:
        total count, the query translation and the top results with titles."""
        key = hashlib.sha1(f"{term}|{retmax}".encode("utf-8")).hexdigest()
        path = self.live_dir / f"{key}.json"
        if use_cache and path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            data["cached"] = True
            return data
        params = {"db": "pubmed", "term": term, "retmax": retmax, "sort": "relevance",
                  "retmode": "json"}
        res = self._call("esearch.fcgi", **params).json().get("esearchresult", {})
        ids = res.get("idlist", [])
        summaries = {}
        if ids:
            body = self._call("esummary.fcgi", method="POST", db="pubmed", id=",".join(ids),
                              retmode="json").json().get("result", {})
            for pmid in ids:
                s = body.get(pmid) or {}
                authors = [a.get("name") for a in s.get("authors", []) if a.get("name")]
                summaries[pmid] = {"pmid": pmid, "title": s.get("title", ""),
                                   "journal": s.get("source", ""),
                                   "year": (s.get("pubdate") or "")[:4],
                                   "authors": authors[:3] + (["et al."] if len(authors) > 3 else [])}
        data = {"term": term, "count": int(res.get("count") or 0),
                "query_translation": res.get("querytranslation", ""),
                "results": [summaries.get(p, {"pmid": p, "title": ""}) for p in ids],
                "fetched_at": time.strftime("%Y-%m-%d %H:%M"), "cached": False}
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return data
