import json

from publens_ws3 import OverviewPipeline, overview, render_text
from publens_ws3.llm import MockLLM
from publens_ws3.llm.base import LLMResponse

CORE_KEYS = {"question", "sentences", "dropped_pmids"}
SENTENCE_KEYS = {"text", "pmids", "verdicts", "supported"}


def test_end_to_end_mock_catches_injected_errors(make_cfg, sample_questions, sample_hits):
    cfg = make_cfg(**{"llm.extra_body": {"mock_inject": ["bad_pmid", "overclaim", "uncited"]}})
    q = sample_questions[0]
    result = OverviewPipeline(cfg).run(q.question, sample_hits[q.id], qid=q.id).to_dict()

    assert CORE_KEYS <= set(result)                      # WS4 contract
    for s in result["sentences"]:
        assert SENTENCE_KEYS <= set(s)
    json.dumps(result)                                   # JSON-serializable
    assert result["dropped_pmids"] == ["99999999"]       # Check 1 dropped the fake PMID
    overclaim = [s for s in result["sentences"] if "cures every patient" in s["text"]][0]
    assert overclaim["supported"] is False               # Check 2 flagged the overclaim
    uncited = [s for s in result["sentences"] if s["support_mode"] == "uncited"]
    assert len(uncited) == 1 and not uncited[0]["supported"]
    copied = [s for s in result["sentences"] if s["support_mode"] == "single"]
    assert copied and all(s["supported"] for s in copied)
    assert result["evidence"] and result["given_pmids"] == [h.pmid for h in sample_hits[q.id]]
    assert result["meta"]["config"]["scorer"] == "lexical"
    assert "OK" in render_text(result)


def test_overview_function_entry_point(make_cfg, sample_questions, sample_hits):
    q = sample_questions[1]
    hits = [h.to_dict() for h in sample_hits[q.id]]      # plain dicts, as WS2 returns them
    result = overview(q.question, hits, config=make_cfg())
    assert result["answerable"] and result["support_rate"] == 1.0


def test_no_hits_gives_abstention(make_cfg):
    result = OverviewPipeline(make_cfg()).run("Anything?", []).to_dict()
    assert result["answerable"] is False
    assert result["sentences"][0]["support_mode"] == "abstention"


def test_unrelated_evidence_leads_to_abstention(make_cfg, sample_hits):
    result = OverviewPipeline(make_cfg()).run(
        "What is the boiling point of liquid nitrogen?", sample_hits["syn-q1"]).to_dict()
    assert result["answerable"] is False


def test_top_k_limits_evidence(make_cfg, sample_hits):
    result = OverviewPipeline(make_cfg(**{"generation.top_k": 2})).run(
        "Is metformin associated with colorectal cancer?", sample_hits["syn-q1"]).to_dict()
    assert len(result["given_pmids"]) == 2


class ScriptedLLM:
    """Returns pre-written replies in order (to test retries and repair)."""
    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def complete(self, messages, **params):
        self.calls.append(messages)
        return LLMResponse(self.replies.pop(0), self.name, {"total_tokens": 10})


def test_parse_retry_then_success(make_cfg, sample_hits):
    good = json.dumps({"answerable": True, "sentences": [
        {"text": "Atorvastatin pretreatment reduced postoperative atrial fibrillation after bypass surgery.",
         "pmids": ["99200001"]}]})
    llm = ScriptedLLM(['{"answerable": true, "sentences": [{"text": "cut', good])
    result = OverviewPipeline(make_cfg(), llm=llm).run("Do statins reduce AF?", sample_hits["syn-q2"]).to_dict()
    assert len(llm.calls) == 2 and result["meta"]["llm_calls"] == 2
    assert result["sentences"][0]["supported"]
    assert result["meta"]["usage"]["total_tokens"] == 20


def test_parse_failure_is_reported_not_raised(make_cfg, sample_hits):
    llm = ScriptedLLM(["{broken", "{still broken"])
    result = OverviewPipeline(make_cfg(), llm=llm).run("Q?", sample_hits["syn-q2"]).to_dict()
    assert result["answerable"] is False and "error" in result["meta"]


def test_repair_drop_and_regenerate(make_cfg, sample_questions, sample_hits):
    q = sample_questions[0]
    inject = {"llm.extra_body": {"mock_inject": ["overclaim"]}}
    base = OverviewPipeline(make_cfg(**inject)).run(q.question, sample_hits[q.id]).to_dict()
    assert base["support_rate"] < 1.0
    for mode in ("drop", "regenerate"):
        res = OverviewPipeline(make_cfg(**inject, **{"repair.mode": mode})).run(
            q.question, sample_hits[q.id]).to_dict()
        assert res["support_rate"] == 1.0
        assert res["meta"]["repair"]["first_pass_support_rate"] < 1.0
        assert res["meta"]["repair"]["applied"] is True


def test_text_output_format(make_cfg, sample_questions, sample_hits):
    q = sample_questions[2]
    res = OverviewPipeline(make_cfg(**{"generation.output_format": "text"})).run(
        q.question, sample_hits[q.id]).to_dict()
    assert res["meta"]["parse_mode"] == "text"
    assert all(s["pmids"] for s in res["sentences"])


def test_mock_llm_is_deterministic():
    msgs = [{"role": "user", "content": "Question: x?\n\nReturn ONLY a JSON object\n\nAbstracts:\n\n[PMID 1] (2020) T\nX is y."}]
    assert MockLLM().complete(msgs).text == MockLLM().complete(msgs).text
