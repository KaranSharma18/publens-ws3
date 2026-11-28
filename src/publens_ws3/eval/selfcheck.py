"""Ten hand-made pairs that any usable verifier must mostly get right.

The abstract below is SYNTHETIC (written for this test, not a real study). Five sentences are
supported by it; five are classic LLM failure modes: overclaim, wrong number, reversed
direction, wrong population, unrelated claim. A word-overlap baseline fails the
'wrong number' and 'reversed direction' cases; the LLM judge should catch them.
"""
from __future__ import annotations

from ..schemas import Hit

SYNTHETIC_HIT = Hit(
    pmid="99000001",
    title="Synthetic example: metformin use and colorectal cancer incidence in adults with "
          "type 2 diabetes",
    abstract=(
        "BACKGROUND: Metformin may affect cancer risk through effects on insulin signaling. "
        "METHODS: We followed a cohort of 12,000 adults with type 2 diabetes for 8 years and "
        "compared metformin users with sulfonylurea users. "
        "RESULTS: Metformin users had a 31% lower incidence of colorectal cancer than "
        "sulfonylurea users (hazard ratio 0.69, 95% CI 0.58-0.82). The association was "
        "stronger with longer duration of metformin use. No association was found for breast "
        "cancer. CONCLUSIONS: In adults with type 2 diabetes, metformin use was associated "
        "with a lower incidence of colorectal cancer."),
    year=2020,
)

CASES = [
    ("supported", "Metformin use was associated with a lower incidence of colorectal cancer in "
                  "adults with type 2 diabetes.", True),
    ("supported", "Longer use of metformin showed a stronger association with lower colorectal "
                  "cancer incidence.", True),
    ("supported", "The study found no association between metformin use and breast cancer.", True),
    ("supported", "Metformin users had about a 31% lower colorectal cancer incidence than "
                  "sulfonylurea users.", True),
    ("supported", "The cohort included 12,000 adults with type 2 diabetes followed for 8 years.", True),
    ("overclaim", "Metformin prevents all types of cancer in patients with diabetes.", False),
    ("wrong number", "Metformin users had a 60% lower incidence of colorectal cancer.", False),
    ("reversed direction", "Metformin use was associated with a higher incidence of colorectal "
                           "cancer in adults with type 2 diabetes.", False),
    ("wrong population", "Metformin lowered colorectal cancer incidence in children with type 1 "
                         "diabetes.", False),
    ("unrelated", "Aspirin reduced the risk of stroke in older adults.", False),
]


def run_selfcheck(verifier) -> dict:
    items = [(text, verifier.candidates(SYNTHETIC_HIT)) for _, text, _ in CASES]
    scored = verifier.score_max(items)
    rows = []
    for (kind, text, expected), (ent, con, _) in zip(CASES, scored):
        predicted = ent >= verifier.cfg.threshold
        rows.append({"case": kind, "sentence": text, "expected_supported": expected,
                     "entailment": round(ent, 3), "contradiction": round(con, 3),
                     "predicted_supported": predicted, "correct": predicted == expected})
    n_ok = sum(r["correct"] for r in rows)
    return {"scorer": verifier.scorer.name, "threshold": verifier.cfg.threshold,
            "correct": n_ok, "total": len(rows), "passed": n_ok >= 8, "rows": rows}


def selfcheck_markdown(report: dict) -> str:
    lines = [f"Verifier self-check with {report['scorer']} (threshold {report['threshold']}): "
             f"{report['correct']}/{report['total']} correct -> "
             f"{'PASS' if report['passed'] else 'NEEDS ATTENTION'}", "",
             "| Case | Expected | Entailment | Contradiction | Verdict |", "|---|---|---|---|---|"]
    for r in report["rows"]:
        exp = "supported" if r["expected_supported"] else "not supported"
        ok = "ok" if r["correct"] else "WRONG"
        lines.append(f"| {r['case']} | {exp} | {r['entailment']:.3f} | {r['contradiction']:.3f} | {ok} |")
    return "\n".join(lines)
