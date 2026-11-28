import pytest

from publens_ws3.config import VerifierConfig
from publens_ws3.schemas import Hit, ParsedSentence
from publens_ws3.verify import LexicalScorer, Verifier, check_citations, premise_candidates, relabel


class KeywordScorer:
    """Deterministic fake NLI: entailed iff every keyword of the hypothesis is in the premise;
    contradiction iff the hypothesis says 'higher' where the premise says 'lower'."""
    name = "keyword-fake"

    def score(self, pairs):
        out = []
        for premise, hyp in pairs:
            p, h = premise.lower(), hyp.lower()
            words = [w.strip(".,;") for w in h.split() if len(w) > 3]
            ent = 0.95 if all(w in p for w in words) else 0.05
            con = 0.9 if ("higher" in h and "lower" in p) else 0.02
            out.append((ent, con))
        return out


HITS = [
    Hit("11111111", "Drug A and outcome B", "Drug A lowered outcome B in adults. The effect was small."),
    Hit("22222222", "Drug A in children", "Drug A was studied in children. Children tolerated it well."),
]


def test_check_citations_splits_valid_and_dropped():
    valid, dropped = check_citations(["11111111", "PMID 99999999", "11111111", "x"], ["11111111"])
    assert valid == ["11111111"] and dropped == ["99999999"]


def test_premise_candidates_windows_title_and_full():
    hit = Hit("1", "T", "S1. S2. S3. S4. S5.")
    cands = premise_candidates(hit, window_size=3, stride=1)
    assert cands[0] == "T"
    assert "T. S1. S2. S3." in cands and "T. S3. S4. S5." in cands
    assert hit.text in cands               # full abstract also tried
    short = premise_candidates(Hit("2", "", "Only one sentence."), window_size=3)
    assert short == ["Only one sentence."]


def test_verify_labels_and_modes():
    v = Verifier(KeywordScorer(), VerifierConfig(threshold=0.5))
    sentences = [
        ParsedSentence("Drug lowered outcome adults", ["11111111"]),            # supported
        ParsedSentence("Drug raised outcome everyone", ["11111111", "99999999"]),  # unsupported + dropped
        ParsedSentence("Drug outcome higher", ["11111111"]),                    # contradicted
        ParsedSentence("Uncited claim here", []),                               # uncited
    ]
    res = v.verify(sentences, HITS)
    assert res[0].supported and res[0].support_mode == "single"
    assert not res[1].supported and res[1].dropped_pmids == ["99999999"]
    assert res[2].contradicted and res[2].details["11111111"].label == "contradicted"
    assert res[3].support_mode == "uncited" and not res[3].supported


def test_combined_citations_support_synthesis():
    v = Verifier(KeywordScorer(), VerifierConfig(threshold=0.5, combine_citations=True))
    s = ParsedSentence("Drug lowered outcome; children tolerated", ["11111111", "22222222"])
    res = v.verify([s], HITS)[0]
    assert res.supported and res.support_mode == "combined"
    v2 = Verifier(KeywordScorer(), VerifierConfig(threshold=0.5, combine_citations=False))
    assert not v2.verify([s], HITS)[0].supported


def test_abstention_mode_when_not_answerable():
    v = Verifier(KeywordScorer(), VerifierConfig())
    res = v.verify([ParsedSentence("The abstracts do not answer this.", [])], HITS, answerable=False)
    assert res[0].support_mode == "abstention"


def test_relabel_changes_verdicts_without_model_calls():
    v = Verifier(LexicalScorer(), VerifierConfig(threshold=0.5))
    res = v.verify([ParsedSentence("Drug A lowered outcome B in adults", ["11111111"])], HITS)
    from publens_ws3.schemas import OverviewResult
    d = OverviewResult("q", res).to_dict()
    assert d["sentences"][0]["supported"]
    strict = relabel(d, threshold=1.01)
    assert not strict["sentences"][0]["supported"] and strict["support_rate"] == 0.0


def test_lexical_scorer_is_word_overlap():
    (ent, con), = LexicalScorer().score([("metformin lowered cancer risk", "metformin lowered risk")])
    assert ent == pytest.approx(1.0) and con == 0.0
