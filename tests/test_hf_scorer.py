"""Exercises the real transformers code path with a tiny, randomly initialised model built
locally (no download). Scores are meaningless; the plumbing (tokenizer pairs, truncation,
batching, label lookup, caching, pipeline wiring) is what is tested."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from publens_ws3 import OverviewPipeline  # noqa: E402
from publens_ws3.verify import CachedScorer, HFNLIScorer  # noqa: E402


def make_tiny_nli(path, labels=("entailment", "neutral", "contradiction")):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast
    words = ("metformin colorectal cancer lower higher risk adults diabetes study cohort the a "
             "of in with was and users had incidence than").split()
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
    for w in words:
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]",
                                   cls_token="[CLS]", sep_token="[SEP]")
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
                     num_attention_heads=2, intermediate_size=64, max_position_embeddings=128,
                     num_labels=len(labels), id2label=dict(enumerate(labels)),
                     label2id={l: i for i, l in enumerate(labels)})
    torch.manual_seed(0)
    BertForSequenceClassification(cfg).save_pretrained(path)
    fast.save_pretrained(path)
    return str(path)


def test_hf_scorer_plumbing(tmp_path):
    model_dir = make_tiny_nli(tmp_path / "tiny")
    scorer = HFNLIScorer(model_dir, device="cpu", batch_size=3, max_length=32)
    assert (scorer.entail_idx, scorer.contra_idx) == (0, 2)
    long_premise = " ".join(["metformin lower cancer risk in adults"] * 30)   # forces truncation
    pairs = [(long_premise, "metformin lower risk"), ("cohort study", "higher cancer"),
             ("a", "b"), ("users had lower incidence", "metformin users")]
    scores = scorer.score(pairs)
    assert len(scores) == 4
    for ent, con in scores:
        assert 0.0 <= ent <= 1.0 and 0.0 <= con <= 1.0
    assert scorer.score(pairs) == scores                       # deterministic


def test_hf_scorer_label_lookup(tmp_path):
    upper = make_tiny_nli(tmp_path / "upper", labels=("CONTRADICTION", "NEUTRAL", "ENTAILMENT"))
    s = HFNLIScorer(upper, device="cpu")
    assert (s.entail_idx, s.contra_idx) == (2, 0)
    binary = make_tiny_nli(tmp_path / "binary", labels=("entailment", "not_entailment"))
    assert HFNLIScorer(binary, device="cpu").contra_idx is None
    bad = make_tiny_nli(tmp_path / "bad", labels=("LABEL_0", "LABEL_1", "LABEL_2"))
    with pytest.raises(ValueError, match="entailment"):
        HFNLIScorer(bad, device="cpu")


def test_cached_scorer_reuses_scores(tmp_path):
    model_dir = make_tiny_nli(tmp_path / "tiny")

    class Counting:
        name = "counting"

        def __init__(self):
            self.inner = HFNLIScorer(model_dir, device="cpu")
            self.n = 0

        def score(self, pairs):
            self.n += len(pairs)
            return self.inner.score(pairs)

    counting = Counting()
    cached = CachedScorer(counting, tmp_path / "cache")
    pairs = [("metformin lower risk", "lower risk"), ("cohort", "study")]
    first = cached.score(pairs)
    second = cached.score(pairs + [pairs[0]])
    assert counting.n == 2 and second[:2] == first and second[2] == first[0]


def test_pipeline_with_nli_scorer(tmp_path, make_cfg, sample_questions, sample_hits):
    model_dir = make_tiny_nli(tmp_path / "tiny")
    cfg = make_cfg(**{"verifier.scorer": "nli", "verifier.model": model_dir,
                      "verifier.device": "cpu", "verifier.max_length": 64})
    q = sample_questions[0]
    res = OverviewPipeline(cfg).run(q.question, sample_hits[q.id], qid=q.id).to_dict()
    assert res["meta"]["config"]["nli_model"] == model_dir
    for s in res["sentences"]:
        for v in s["verdicts"].values():
            assert 0.0 <= v <= 1.0
