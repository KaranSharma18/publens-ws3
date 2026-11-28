import pytest

from publens_ws3 import overview
from publens_ws3.config import load_config
from publens_ws3.llm import LLMError, LLMResponse
from publens_ws3.schemas import Hit, ParsedSentence
from publens_ws3.verify import LLMJudgeScorer, Verifier, build_scorer
from publens_ws3.verify.judge import parse_verdict

from .conftest import ROOT


class FakeJudge:
    """Returns a fixed verdict per claim; records the prompts it saw."""
    name = "fake-judge"

    def __init__(self, verdicts: dict[str, str], fail_on: tuple[str, ...] = ()):
        self.verdicts = verdicts
        self.fail_on = fail_on
        self.prompts: list[str] = []

    def complete(self, messages, **params):
        user = messages[-1]["content"]
        self.prompts.append(user)
        claim = user.split("CLAIM:\n", 1)[1].split("\n\nReturn ONLY", 1)[0]
        if claim in self.fail_on:
            raise LLMError("HTTP 500")
        return LLMResponse(f'{{"verdict": "{self.verdicts.get(claim, "not_supported")}", '
                           f'"reason": "test"}}', self.name)


@pytest.mark.parametrize("raw, expected", [
    ('{"verdict": "supported", "reason": "x"}', "supported"),
    ('```json\n{"verdict": "Contradicted"}\n```', "contradicted"),
    ('{"verdict": "not supported"}', "not_supported"),
    ("Verdict: not_supported because ...", "not_supported"),
    ("I cannot tell.", None),
])
def test_parse_verdict(raw, expected):
    assert parse_verdict(raw) == expected


def test_scorer_maps_verdicts_to_scores():
    judge = FakeJudge({"A": "supported", "B": "contradicted", "C": "not_supported"})
    scorer = LLMJudgeScorer(judge, max_workers=2)
    assert scorer.score([("ev", "A"), ("ev", "B"), ("ev", "C")]) == [
        (1.0, 0.0), (0.0, 1.0), (0.0, 0.0)]


def test_one_failed_call_counts_as_unsupported_but_all_failing_raises():
    judge = FakeJudge({"A": "supported"}, fail_on=("B",))
    scorer = LLMJudgeScorer(judge, max_workers=1)
    assert scorer.score([("ev", "A"), ("ev", "B")]) == [(1.0, 0.0), (0.0, 0.0)]
    assert scorer.failures == 1
    with pytest.raises(LLMError):
        scorer.score([("ev", "B")])


def test_verifier_sends_whole_abstract_once_per_citation():
    hit = Hit(pmid="1", title="Drug X trial.",
              abstract="We enrolled 100 adults. Drug X lowered blood pressure. No harms were seen. "
                       "More work is needed.")
    cfg = load_config(overrides={"verifier.scorer": "llm_judge"}, use_env=False)
    judge = FakeJudge({"Drug X lowered blood pressure.": "supported"})
    verifier = Verifier(LLMJudgeScorer(judge), cfg.verifier)
    res = verifier.verify([ParsedSentence("Drug X lowered blood pressure.", ["1"])], [hit])
    assert len(judge.prompts) == 1
    assert hit.text in judge.prompts[0]
    assert res[0].supported and res[0].support_mode == "single"


def test_combined_check_gets_all_cited_abstracts():
    hits = [Hit(pmid="1", title="T1", abstract="Drug X lowered blood pressure."),
            Hit(pmid="2", title="T2", abstract="Drug X caused no kidney harm.")]
    claim = "Drug X lowered blood pressure without kidney harm."
    cfg = load_config(overrides={"verifier.scorer": "llm_judge"}, use_env=False)
    judge = FakeJudge({})
    calls = []

    def complete(messages, **params):
        user = messages[-1]["content"]
        calls.append(user)
        verdict = "supported" if "[PMID 1]" in user and "[PMID 2]" in user else "not_supported"
        return LLMResponse(f'{{"verdict": "{verdict}"}}', "fake")

    judge.complete = complete
    res = Verifier(LLMJudgeScorer(judge, max_workers=1), cfg.verifier).verify(
        [ParsedSentence(claim, ["1", "2"])], hits)
    assert res[0].supported and res[0].support_mode == "combined"
    assert len(calls) == 3


def test_default_config_uses_the_judge():
    cfg = load_config(use_env=False)
    assert cfg.verifier.scorer == "llm_judge"
    assert cfg.judge.model == "protected.gpt-5.5" and cfg.judge.base_url == cfg.llm.base_url
    assert cfg.fingerprint()["judge_model"] == "protected.gpt-5.5"


def test_offline_judge_pipeline_end_to_end(tmp_path, sample_questions, sample_hits):
    cfg = load_config(ROOT / "configs" / "offline_judge.toml",
                      overrides={"judge.cache_dir": str(tmp_path / "judge")}, use_env=False)
    assert isinstance(build_scorer(cfg.verifier, cfg.judge), LLMJudgeScorer)
    q = sample_questions[0]
    result = overview(q.question, [h.to_dict() for h in sample_hits[q.id]], config=cfg)
    cited = [s for s in result["sentences"] if s["pmids"]]
    assert cited and any(s["supported"] for s in cited)
    assert result["meta"]["config"]["scorer"] == "llm_judge"
    details = [d for s in cited for d in s["details"].values()]
    assert details and all(d["reason"].startswith("mock:") for d in details)


def test_report_shows_question_evidence_sentences_and_reasons(tmp_path, sample_questions,
                                                             sample_hits):
    from publens_ws3.report import build_report
    cfg = load_config(ROOT / "configs" / "offline_judge.toml",
                      overrides={"judge.cache_dir": str(tmp_path / "judge"),
                                 "llm.extra_body": {"mock_inject": ["bad_pmid", "overclaim"]}},
                      use_env=False)
    q = sample_questions[0]
    result = overview(q.question, [h.to_dict() for h in sample_hits[q.id]], config=cfg, qid=q.id)
    page = build_report([result], {q.id: q})
    assert q.question in page
    assert all(f"PMID {h.pmid}" in page for h in sample_hits[q.id])   # every abstract fed
    assert "Not supported" in page and "dropped" in page               # injected errors visible
    assert "mock:" in page                                             # judge reasons
    assert "<script" not in page


def test_visible_reasoning_is_ignored():
    raw = ('<thought>Verdict: supported? No.</thought>```json\n'
           '{"verdict": "not_supported", "reason": "only in men"}\n```')
    from publens_ws3.verify.judge import parse_judgement
    assert parse_judgement(raw) == ("not_supported", "only in men")


def test_rate_limiter_spaces_requests():
    import time
    from publens_ws3.llm.openai_compat import RateLimiter
    rl = RateLimiter(requests_per_minute=600)   # 0.1 s apart
    t = time.monotonic()
    for _ in range(3):
        rl.wait()
    assert time.monotonic() - t >= 0.15   # 2 gaps of 0.1 s; Windows timers can wake early


def test_gemini_preset_uses_its_own_key_variable():
    cfg = load_config(ROOT / "configs" / "gemini.toml", use_env=False)
    assert cfg.llm.provider == cfg.judge.provider == "gemini"
    assert cfg.llm.api_key_env == cfg.judge.api_key_env == "GEMINI_API_KEY"
    assert cfg.judge.model != cfg.llm.model


def test_grade_against_expert_and_report(tmp_path, sample_questions, sample_hits):
    from publens_ws3.eval import grade_results, grade_summary
    from publens_ws3.llm import MockLLM
    from publens_ws3.report import build_report
    cfg = load_config(ROOT / "configs" / "offline_judge.toml",
                      overrides={"judge.cache_dir": str(tmp_path / "judge")}, use_env=False)
    qs = {q.id: q for q in sample_questions}
    results = [overview(q.question, [h.to_dict() for h in sample_hits[q.id]], config=cfg, qid=q.id)
               for q in sample_questions]
    graded = grade_results(results, qs, MockLLM(), max_workers=2)
    assert all(r["expert_grade"]["agreement"] == "partially_agrees" for r in graded)
    s = grade_summary(graded, qs)
    assert s["n_graded"] == len(results) and s["agree_rate"] == 0.0
    page = build_report(graded, qs)
    assert "Partly agrees with expert" in page and "Review" in page
