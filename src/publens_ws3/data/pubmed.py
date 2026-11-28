"""PubMed E-utilities client with an on-disk cache (ESearch + EFetch).

* Rate limit: NCBI allows 3 requests/second without an API key, 10 with one.
* Every article fetched is stored in cache/pubmed/abstracts.sqlite, so each PMID is
  downloaded once and later runs work offline.
* Every ESearch response is saved with a timestamp (PubMed's index changes daily).
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

from ..schemas import Hit

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"


def _text(el) -> str:
    return "".join(el.itertext()).strip() if el is not None else ""


def parse_pubmed_xml(xml: bytes | str) -> list[dict]:
    """Parse an EFetch PubmedArticleSet into simple dicts."""
    root = ET.fromstring(xml)
    records = []
    for art in root.iter("PubmedArticle"):
        citation = art.find("MedlineCitation")
        if citation is None:
            continue
        pmid = _text(citation.find("PMID"))
        article = citation.find("Article")
        title = _text(article.find("ArticleTitle")) if article is not None else ""
        parts = []
        if article is not None:
            for ab in article.findall("Abstract/AbstractText"):
                body = _text(ab)
                if not body:
                    continue
                label = ab.get("Label")
                parts.append(f"{label.upper()}: {body}" if label else body)
        year = None
        if article is not None:
            pub = article.find("Journal/JournalIssue/PubDate")
            if pub is not None:
                y = _text(pub.find("Year")) or _text(pub.find("MedlineDate"))[:4]
                year = int(y) if y[:4].isdigit() else None
            if year is None:
                y = _text(article.find("ArticleDate/Year"))
                year = int(y) if y.isdigit() else None
        journal = _text(article.find("Journal/Title")) if article is not None else ""
        mesh = [_text(d) for d in citation.findall("MeshHeadingList/MeshHeading/DescriptorName")]
        pub_types = ([_text(p) for p in article.findall("PublicationTypeList/PublicationType")]
                     if article is not None else [])
        records.append({"pmid": pmid, "title": title, "abstract": " ".join(parts),
                        "year": year, "journal": journal, "mesh": mesh,
                        "publication_types": pub_types})
    return records


class PubMedClient:
    def __init__(self, cache_dir: str | Path = "cache/pubmed", api_key: str | None = None,
                 email: str = "", tool: str = "publens-ws3", requests_per_second: float = 3.0,
                 session: requests.Session | None = None, max_retries: int = 4):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.cache_dir / "esearch").mkdir(exist_ok=True)
        self.api_key = api_key
        self.email = email
        self.tool = tool
        self.min_interval = 1.0 / max(0.1, requests_per_second)
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self._last_call = 0.0
        self.db = sqlite3.connect(str(self.cache_dir / "abstracts.sqlite"))
        self.db.execute("CREATE TABLE IF NOT EXISTS articles "
                        "(pmid TEXT PRIMARY KEY, json TEXT, fetched TEXT)")
        self.db.commit()

    @classmethod
    def from_config(cls, cfg) -> "PubMedClient":
        """cfg: PubMedConfig."""
        return cls(cache_dir=cfg.cache_dir, api_key=os.environ.get(cfg.api_key_env) or None,
                   email=cfg.email, tool=cfg.tool, requests_per_second=cfg.requests_per_second)

    # -- HTTP --------------------------------------------------------------------------
    def _params(self, **params) -> dict:
        params = {k: v for k, v in params.items() if v is not None}
        params["tool"] = self.tool
        if self.email:
            params["email"] = self.email
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    def _call(self, endpoint: str, method: str = "GET", **params) -> requests.Response:
        last = None
        for attempt in range(self.max_retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.monotonic()
            try:
                if method == "POST":
                    resp = self.session.post(EUTILS + endpoint, data=self._params(**params),
                                             timeout=60)
                else:
                    resp = self.session.get(EUTILS + endpoint, params=self._params(**params),
                                            timeout=60)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = str(exc)
            else:
                if resp.status_code == 200:
                    return resp
                last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in (429, 500, 502, 503, 504):
                    break
            time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"E-utilities {endpoint} failed: {last}")

    # -- ESearch -----------------------------------------------------------------------
    def esearch(self, term: str, retmax: int = 20, sort: str = "relevance",
                mindate: str | int | None = None, maxdate: str | int | None = None,
                datetype: str = "pdat", use_cache: bool = True) -> list[str]:
        """Ranked PMIDs. sort='relevance' is PubMed's Best Match. Dates must come in pairs,
        so a lone maxdate gets mindate=1800."""
        if maxdate and not mindate:
            mindate = 1800
        params = {"db": "pubmed", "term": term, "retmax": retmax, "sort": sort,
                  "retmode": "json"}
        if maxdate:
            params.update({"datetype": datetype, "mindate": str(mindate), "maxdate": str(maxdate)})
        key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()
        path = self.cache_dir / "esearch" / f"{key}.json"
        if use_cache and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["idlist"]
        resp = self._call("esearch.fcgi", **params)
        result = resp.json().get("esearchresult", {})
        record = {"params": params, "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "count": result.get("count"), "idlist": result.get("idlist", []),
                  "querytranslation": result.get("querytranslation")}
        path.write_text(json.dumps(record, indent=1), encoding="utf-8")
        return record["idlist"]

    # -- EFetch ------------------------------------------------------------------------
    def cached(self, pmids: list[str]) -> dict[str, dict]:
        found: dict[str, dict] = {}
        ids = [str(p) for p in pmids]
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for pmid, blob in self.db.execute(
                    f"SELECT pmid, json FROM articles WHERE pmid IN ({marks})", chunk):
                found[pmid] = json.loads(blob)
        return found

    def efetch(self, pmids: list[str], batch_size: int = 200) -> dict[str, dict]:
        ids = list(dict.fromkeys(str(p) for p in pmids if p))
        found = self.cached(ids)
        missing = [p for p in ids if p not in found]
        for i in range(0, len(missing), batch_size):
            chunk = missing[i:i + batch_size]
            resp = self._call("efetch.fcgi", method="POST", db="pubmed", id=",".join(chunk),
                              retmode="xml")
            now = time.strftime("%Y-%m-%dT%H:%M:%S")
            rows = []
            for rec in parse_pubmed_xml(resp.content):
                found[rec["pmid"]] = rec
                rows.append((rec["pmid"], json.dumps(rec, ensure_ascii=False), now))
            self.db.executemany("INSERT OR REPLACE INTO articles VALUES (?, ?, ?)", rows)
            self.db.commit()
        return found

    def get_hits(self, pmids: list[str], require_abstract: bool = True) -> list[Hit]:
        records = self.efetch(pmids)
        hits = []
        for p in pmids:
            rec = records.get(str(p))
            if rec and (rec.get("abstract") or not require_abstract):
                hits.append(Hit.from_dict(rec))
        return hits


class JsonAbstractStore:
    """Offline stand-in for PubMedClient: {pmid: {title, abstract, year}} in a JSON file.
    Used by tests and the bundled sample data."""

    def __init__(self, path: str | Path | dict):
        if isinstance(path, dict):
            self.data = {str(k): v for k, v in path.items()}
        else:
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(raw, list):
                raw = {str(r["pmid"]): r for r in raw}
            self.data = {str(k): v for k, v in raw.items() if isinstance(v, dict)}

    def efetch(self, pmids: list[str], batch_size: int = 200) -> dict[str, dict]:
        return {str(p): {"pmid": str(p), **self.data[str(p)]} for p in pmids
                if str(p) in self.data}

    def get_hits(self, pmids: list[str], require_abstract: bool = True) -> list[Hit]:
        recs = self.efetch(pmids)
        return [Hit.from_dict(recs[str(p)]) for p in pmids
                if str(p) in recs and (recs[str(p)].get("abstract") or not require_abstract)]

    def esearch(self, term: str, retmax: int = 20, **_) -> list[str]:
        from ..text_utils import content_tokens
        q = set(content_tokens(term))
        scored = []
        for pmid, rec in self.data.items():
            toks = set(content_tokens(f"{rec.get('title', '')} {rec.get('abstract', '')}"))
            overlap = len(q & toks)
            if overlap:
                scored.append((overlap, pmid))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [p for _, p in scored[:retmax]]
