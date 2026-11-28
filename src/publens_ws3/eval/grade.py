"""Compare each generated overview with the BioASQ expert answer.

The judge (Check 2) only says whether a sentence matches the abstract it cites. That cannot
tell you whether the answer is *right*: the generator could faithfully cite a weak or off-topic
abstract. BioASQ gives an expert-written ideal answer (and a yes/no or entity exact answer), so a
grader LLM compares our overview with it and lists what we got right, missed or got wrong.

    uv run ws3 grade --results results/test50_gold.jsonl --questions data/bioasq/ws3_test50.json

The grader is its own model ([grader], default Claude Opus 5 through TAMU), a different family
from both the generator (Gemini) and the judge (GPT-5.5). It also pulls the system's exact
answers out of the prose, so the BioASQ metrics in bioasq_metrics.py can be computed.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from ..parse import extract_json_object
from .bioasq_metrics import question_metrics, run_metrics, run_metrics_markdown

GRADE_PROMPT_VERSION = "g2"
AGREEMENTS = ("agrees", "partially_agrees", "disagrees", "no_answer")

GRADE_SYSTEM = ("You are a biomedical expert grading a system's answer against an expert "
                "reference answer. Be precise and strict about facts, not about wording.")

GRADE_TEMPLATE = """You compare a system's answer with an expert reference answer to a biomedical question.

QUESTION ({qtype}):
{question}

EXPERT REFERENCE ANSWER:
{ideal}
{exact_block}
SYSTEM ANSWER:
{system}

Decide:
- "agreement":
  "agrees" = same main conclusion and no factual error,
  "partially_agrees" = same direction but missing key points or with a minor error,
  "disagrees" = different main conclusion, or a serious factual error,
  "no_answer" = the system declined to answer.
- "system_yesno": for yes/no questions, the system's overall answer: "yes", "no" or "unclear"; otherwise null.
- "system_exact": the system's exact answer, taken only from the SYSTEM ANSWER (never from the expert answer):
  yes/no question -> "yes", "no" or "unclear";
  factoid question -> a list of up to 5 short entity names the system gives as the answer, best first;
  list question -> a list of every distinct item the system names as part of the answer, as short names;
  summary question -> null.
- "correct_points": key expert points the system states correctly (short phrases).
- "missing_points": key expert points the system leaves out.
- "wrong_points": statements in the system answer that conflict with the expert answer.

Return ONLY a JSON object: {{"agreement": "...", "system_yesno": ..., "system_exact": ..., "correct_points": [...], "missing_points": [...], "wrong_points": [...], "reason": "<one or two sentences>"}}"""


def _ideal_text(q) -> str:
    ideal = q.ideal_answer
    if isinstance(ideal, list):
        ideal = ideal[0] if ideal else ""
    return (ideal or "").strip()


def _exact_text(q) -> str:
    exact = q.exact_answer
    if exact in (None, "", []):
        return ""
    if isinstance(exact, str):
        return exact
    flat = []
    for item in exact if isinstance(exact, list) else [exact]:   # [[syn1, syn2], [..]] or [..]
        flat.append(" / ".join(map(str, item)) if isinstance(item, list) else str(item))
    return "; ".join(flat)


def system_answer_text(result: dict) -> str:
    sents = result.get("sentences") or []
    return " ".join(s.get("text", "") for s in sents).strip()


def build_grade_messages(result: dict, q) -> list[dict]:
    exact = _exact_text(q)
    exact_block = f"\nEXPERT EXACT ANSWER: {exact}\n" if exact else ""
    user = GRADE_TEMPLATE.format(qtype=q.type or "unknown", question=result.get("question", ""),
                                 ideal=_ideal_text(q) or "(none given)", exact_block=exact_block,
                                 system=system_answer_text(result) or "(empty)")
    return [{"role": "system", "content": GRADE_SYSTEM}, {"role": "user", "content": user}]


def _as_list(v) -> list[str]:
    if isinstance(v, list):
        return [str(x) for x in v if str(x).strip()]
    return [str(v)] if v else []


def parse_grade(raw: str) -> dict | None:
    obj = extract_json_object(raw or "")
    if not isinstance(obj, dict):
        return None
    agreement = str(obj.get("agreement", "")).strip().lower().replace(" ", "_")
    if agreement not in AGREEMENTS:
        return None
    yn = obj.get("system_yesno")
    yn = str(yn).strip().lower() if yn not in (None, "", "null") else None
    exact = obj.get("system_exact")
    if isinstance(exact, list):
        exact = [str(x).strip() for x in exact if str(x).strip()]
    elif exact in ("", "null"):
        exact = None
    return {"agreement": agreement, "system_yesno": yn, "system_exact": exact,
            "correct_points": _as_list(obj.get("correct_points")),
            "missing_points": _as_list(obj.get("missing_points")),
            "wrong_points": _as_list(obj.get("wrong_points")),
            "reason": str(obj.get("reason") or "").strip()}


def grade_one(result: dict, q, llm) -> dict:
    if q is None:
        return {"agreement": None, "error": "question not in the questions file"}
    if not _ideal_text(q) and not _exact_text(q):
        return {"agreement": None, "error": "no expert answer for this question"}
    try:
        reply = llm.complete(build_grade_messages(result, q))
    except Exception as exc:  # keep going; the row records the failure
        print(f"[grade] {result.get('qid')}: call failed: {exc}", file=sys.stderr)
        return {"agreement": None, "error": f"grader call failed: {exc}"[:300]}
    grade = parse_grade(reply.text)
    if grade is None:
        return {"agreement": None, "error": f"unreadable grader reply: {reply.text[:200]}"}
    grade["expert_yesno"] = None
    grade["yesno_correct"] = None
    if (q.type or "").lower() == "yesno":
        expert = _exact_text(q).strip().lower()
        grade["expert_yesno"] = expert or None
        if expert in ("yes", "no"):
            grade["yesno_correct"] = grade["system_yesno"] == expert
    sys_exact = grade.get("system_exact")
    if (q.type or "").lower() == "yesno" and not isinstance(sys_exact, str):
        sys_exact = grade["system_yesno"]
    grade["metrics"] = question_metrics(q.type, sys_exact, q.exact_answer,
                                        system_answer_text(result), _ideal_text(q))
    grade["prompt_version"] = GRADE_PROMPT_VERSION
    grade["grader"] = getattr(llm, "name", "?")
    return grade


def grade_results(results: list[dict], questions: dict, llm, max_workers: int = 4) -> list[dict]:
    """Returns copies of `results`, each with an `expert_grade` dict."""
    def work(r):
        return {**r, "expert_grade": grade_one(r, questions.get(str(r.get("qid"))), llm)}
    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        return list(pool.map(work, results))


def grade_summary(graded: list[dict], questions: dict | None = None) -> dict:
    questions = questions or {}
    rows = [r.get("expert_grade") or {} for r in graded]
    done = [g for g in rows if g.get("agreement")]
    counts = {a: sum(g["agreement"] == a for g in done) for a in AGREEMENTS}
    yn = [g for g in done if g.get("yesno_correct") is not None]
    by_type: dict[str, dict] = {}
    for r, g in zip(graded, rows):
        if not g.get("agreement"):
            continue
        q = questions.get(str(r.get("qid")))
        t = (q.type if q is not None else "") or "unknown"
        d = by_type.setdefault(t, {"n": 0, "agrees": 0})
        d["n"] += 1
        d["agrees"] += g["agreement"] == "agrees"
    official = run_metrics([g.get("metrics") or {} for g in done])
    return {"bioasq": official, "n_questions": len(graded), "n_graded": len(done),
            "n_failed": len(rows) - len(done), "agreement": counts,
            "agree_rate": round(counts["agrees"] / len(done), 4) if done else None,
            "yesno_n": len(yn),
            "yesno_accuracy": round(sum(g["yesno_correct"] for g in yn) / len(yn), 4) if yn else None,
            "by_type": by_type}


def grade_summary_markdown(s: dict) -> str:
    pct = lambda x: "n/a" if x is None else f"{x:.0%}"  # noqa: E731
    lines = ["### Agreement with BioASQ expert answers (LLM grader)", "",
             f"Graded {s['n_graded']}/{s['n_questions']} questions"
             + (f" ({s['n_failed']} could not be graded)" if s["n_failed"] else "") + ".", "",
             "| Agreement | Questions |", "|---|---|"]
    for a in AGREEMENTS:
        lines.append(f"| {a.replace('_', ' ')} | {s['agreement'][a]} |")
    lines += ["", f"Fully agrees with the expert: **{pct(s['agree_rate'])}**",
              f"Yes/no accuracy: **{pct(s['yesno_accuracy'])}** (n={s['yesno_n']})", "",
              "| Question type | n | Agrees |", "|---|---|---|"]
    for t, d in sorted(s["by_type"].items()):
        lines.append(f"| {t} | {d['n']} | {pct(d['agrees'] / d['n'] if d['n'] else None)} |")
    if s.get("bioasq"):
        lines += ["", run_metrics_markdown(s["bioasq"])]
    return "\n".join(lines)


def write_jsonl(rows: list[dict], path) -> None:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
