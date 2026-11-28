"""Error analysis sheet: every unsupported sentence with its best evidence window, ready for
manual categorization (fill the `category` column).

Suggested categories (see WS3_GUIDE.md):
  overclaim            stronger or broader than the abstract (causal vs associated, "all")
  wrong_detail         wrong number, dose, duration, population or outcome
  wrong_citation       the claim is true for another given abstract, not the cited one
  synthesis            needs two abstracts together (combined check also failed)
  outside_knowledge    not in any given abstract
  verifier_miss        actually supported; the NLI model was wrong (a false negative)
  uncited              no valid citation (Check 1 dropped it or none was given)
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

COLUMNS = ["qid", "question", "sentence_index", "sentence", "pmids", "dropped_pmids",
           "support_mode", "max_entailment", "max_contradiction", "best_window", "category",
           "notes"]


def unsupported_rows(results: list[dict]) -> list[dict]:
    rows = []
    for r in results:
        if not r.get("answerable", True):
            continue
        for s in r.get("sentences", []):
            if s.get("supported") or s.get("support_mode") == "abstention":
                continue
            details = s.get("details") or {}
            best = max(details.values(), key=lambda d: d["entailment"], default=None)
            rows.append({
                "qid": r.get("qid"), "question": r.get("question"),
                "sentence_index": s.get("index"), "sentence": s.get("text"),
                "pmids": " ".join(s.get("pmids") or []),
                "dropped_pmids": " ".join(s.get("dropped_pmids") or []),
                "support_mode": s.get("support_mode"),
                "max_entailment": round(best["entailment"], 3) if best else "",
                "max_contradiction": round(max(d["contradiction"] for d in details.values()), 3)
                if details else "",
                "best_window": best.get("best_window", "") if best else "",
                "category": "uncited" if s.get("support_mode") == "uncited" else "",
                "notes": "",
            })
    return rows


def export_error_sheet(results: list[dict], path: str | Path, n: int | None = None,
                       seed: int = 42) -> int:
    rows = unsupported_rows(results)
    if n is not None and len(rows) > n:
        rows = random.Random(seed).sample(rows, n)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)
