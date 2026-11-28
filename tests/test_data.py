import json

from publens_ws3.data import (FileHits, GoldHits, PubMedKeywordHits, TrecRunHits, build_hits,
                              load_hits, load_questions, normalize_question, parse_pubmed_xml,
                              prepare_bioasq, split_questions)

from .conftest import SAMPLE, write_json

PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
 <PubmedArticle><MedlineCitation><PMID>99000123</PMID><Article>
   <Journal><JournalIssue><PubDate><Year>2021</Year></PubDate></JournalIssue><Title>Synthetic J</Title></Journal>
   <ArticleTitle>Synthetic <i>title</i> one</ArticleTitle>
   <Abstract><AbstractText Label="BACKGROUND">Some background.</AbstractText>
             <AbstractText Label="RESULTS">X was lower (<i>P</i> = 0.01).</AbstractText></Abstract>
   <PublicationTypeList><PublicationType>Randomized Controlled Trial</PublicationType></PublicationTypeList>
  </Article>
  <MeshHeadingList><MeshHeading><DescriptorName>Metformin</DescriptorName></MeshHeading></MeshHeadingList>
 </MedlineCitation></PubmedArticle>
 <PubmedArticle><MedlineCitation><PMID>99000124</PMID><Article>
   <Journal><JournalIssue><PubDate><MedlineDate>1998 Jan-Feb</MedlineDate></PubDate></JournalIssue></Journal>
   <ArticleTitle>Title only record</ArticleTitle>
 </Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


def test_parse_pubmed_xml():
    recs = parse_pubmed_xml(PUBMED_XML)
    assert recs[0]["pmid"] == "99000123"
    assert recs[0]["title"] == "Synthetic title one"
    assert recs[0]["abstract"] == "BACKGROUND: Some background. RESULTS: X was lower (P = 0.01)."
    assert recs[0]["year"] == 2021 and recs[0]["mesh"] == ["Metformin"]
    assert recs[0]["publication_types"] == ["Randomized Controlled Trial"]
    assert recs[1]["year"] == 1998 and recs[1]["abstract"] == ""


def test_normalize_bioasq_question():
    raw = json.loads((SAMPLE / "bioasq_sample.json").read_text())["questions"][0]
    rec = normalize_question(raw)
    assert rec.id == "syn-q1" and rec.type == "yesno"
    assert rec.gold_pmids == ["99100001", "99100002", "99100003", "99100004"]
    assert rec.snippets[0]["pmid"] == "99100001" and rec.snippets[0]["begin_section"] == "abstract"
    assert isinstance(rec.ideal_answer, str)


def test_split_is_deterministic():
    items = [{"id": str(i)} for i in range(100)]
    d1, t1 = split_questions(items, seed=42, n_dev=10, n_test=20)
    d2, t2 = split_questions(items, seed=42, n_dev=10, n_test=20)
    assert d1 == d2 and t1 == t2 and len(d1) == 10 and len(t1) == 20
    assert not {x["id"] for x in d1} & {x["id"] for x in t1}


def test_prepare_bioasq_and_split_file(tmp_path):
    m = prepare_bioasq(SAMPLE / "bioasq_sample.json", tmp_path / "b", n_dev=1, n_test=2, n_ws3=2)
    assert m["n_dev"] == 1 and m["n_test"] == 2
    assert len(load_questions(tmp_path / "b" / "ws3_test2.json")) == 2
    split = write_json(tmp_path / "split.json", {"dev": ["syn-q2"], "test": ["syn-q1", "syn-q3"]})
    m2 = prepare_bioasq(SAMPLE / "bioasq_sample.json", tmp_path / "c", split_file=split, n_ws3=2)
    assert m2["dev_ids"] == ["syn-q2"] and set(m2["ws3_test_ids"]) == {"syn-q1", "syn-q3"}


def test_load_simple_question_list():
    from .conftest import ROOT
    qs = load_questions(ROOT / "data" / "dev_questions.json")
    assert len(qs) == 10 and qs[0].keywords


def test_gold_and_keyword_providers(store, sample_questions):
    q = sample_questions[0]
    gold = GoldHits(store, k=2)(q)
    assert [h.pmid for h in gold] == ["99100001", "99100002"]
    kw = PubMedKeywordHits(store, k=3)(q)
    assert kw and all(h.abstract for h in kw)


def test_trec_run_provider(tmp_path, sample_questions):
    corpus = tmp_path / "corpus.jsonl"
    abstracts = json.loads((SAMPLE / "abstracts.json").read_text())
    with open(corpus, "w") as fh:
        for pmid, rec in abstracts.items():
            if isinstance(rec, dict):
                fh.write(json.dumps({"pmid": pmid, "title": rec["title"], "abstract": rec["abstract"],
                                     "year": rec["year"], "source": "gold"}) + "\n")
    run = tmp_path / "run.trec"
    run.write_text("syn-q1 Q0 99100003 1 9.0 hybrid\nsyn-q1 Q0 99100001 2 8.0 hybrid\n"
                   "syn-q1 Q0 99300001 3 1.0 hybrid\n")
    hits = TrecRunHits(run, corpus, k=2)(sample_questions[0])
    assert [h.pmid for h in hits] == ["99100003", "99100001"] and hits[0].rank == 1


def test_build_and_load_hits_file(tmp_path, store, sample_questions):
    out = tmp_path / "hits.json"
    build_hits(sample_questions, GoldHits(store, 8), out, progress=False)
    loaded = load_hits(out)
    assert set(loaded) == {"syn-q1", "syn-q2", "syn-q3"}
    assert FileHits(out)(sample_questions[1])[0].pmid == "99200001"
