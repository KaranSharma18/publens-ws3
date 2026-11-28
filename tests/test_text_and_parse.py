from publens_ws3.parse import extract_json_object, parse_output
from publens_ws3.text_utils import (extract_pmids, normalize_pmid, question_to_keywords,
                                    split_sentences, strip_citations)


def test_split_keeps_abbreviations_and_decimals():
    text = ("Smith et al. reported a 2.5-fold change (95% CI 1.2-3.1). Results differed, e.g. in "
            "women vs. men. The answer is no. Next sentence here.")
    assert split_sentences(text) == [
        "Smith et al. reported a 2.5-fold change (95% CI 1.2-3.1).",
        "Results differed, e.g. in women vs. men.",
        "The answer is no.",
        "Next sentence here.",
    ]


def test_split_moves_trailing_citations_back():
    text = "Risk was lower. [PMID 12345678] Breast cancer showed no link. [PMID 23456789, PMID 34567890]"
    assert split_sentences(text) == ["Risk was lower. [PMID 12345678]",
                                     "Breast cancer showed no link. [PMID 23456789, PMID 34567890]"]


def test_split_handles_bullets_and_newlines():
    text = "- First point [PMID 11111111].\n- Second point [PMID 22222222]."
    assert split_sentences(text) == ["First point [PMID 11111111].", "Second point [PMID 22222222]."]


def test_extract_pmids_formats():
    assert extract_pmids("a [PMID 12345678] b [PMID: 23456789; PMID 34567890] c (12345)") == [
        "12345678", "23456789", "34567890", "12345"]
    assert extract_pmids("see PMID 7654321 for details") == ["7654321"]
    assert extract_pmids("numbered refs [1] [2] are not PMIDs") == []


def test_strip_citations():
    assert strip_citations("Risk was lower [PMID 12345678].") == "Risk was lower."
    assert strip_citations("Risk was lower (PMID: 1234567) overall.") == "Risk was lower overall."


def test_normalize_pmid():
    assert normalize_pmid("PMID: 0012345") == "0012345"
    assert normalize_pmid(12345) == "12345"
    assert normalize_pmid("none") is None


def test_keywords_drop_lay_filler():
    kw = question_to_keywords("Can taking metformin for my diabetes lower my chances of getting colon cancer?")
    assert kw == "metformin diabetes colon cancer"


def test_extract_json_object_tolerates_fences_and_trailing_commas():
    raw = 'Sure!\n```json\n{"answerable": true, "sentences": [{"text": "A.", "pmids": ["1"]},],}\n```'
    assert extract_json_object(raw)["sentences"][0]["text"] == "A."


def test_parse_json_output_merges_listed_and_inline_pmids():
    raw = '{"answerable": true, "sentences": [{"text": "X lowers Y [PMID 22222222].", "pmids": [11111111, "PMID 22222222"]}]}'
    out = parse_output(raw, "json")
    assert out.mode == "json"
    assert out.sentences[0].text == "X lowers Y."
    assert out.sentences[0].raw_pmids == ["11111111", "22222222"]


def test_parse_json_falls_back_to_text_when_no_json():
    raw = "X lowers Y [PMID 11111111]. Z is unchanged [PMID 22222222]."
    out = parse_output(raw, "json")
    assert out.mode == "text_fallback"
    assert [s.raw_pmids for s in out.sentences] == [["11111111"], ["22222222"]]


def test_parse_json_truncated_is_empty():
    out = parse_output('{"answerable": true, "sentences": [{"text": "cut off', "json")
    assert out.mode == "empty"


def test_parse_abstention_json_without_sentences():
    out = parse_output('{"answerable": false, "sentences": []}', "json")
    assert out.answerable is False and out.mode == "json"


def test_text_mode_detects_abstention_and_disagreement():
    out = parse_output("The abstracts do not contain enough information to answer.", "text")
    assert out.answerable is False
    out = parse_output("Results were conflicting across trials [PMID 11111111].", "text")
    assert out.notes_disagreement is True
