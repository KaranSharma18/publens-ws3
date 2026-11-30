# PubLens: live demo script and Q&A preparation

Everything needed to present PubLens next to PubMed, and to answer questions about how it was
built. Technical detail lives in [PUBLENS_GUIDE.md](PUBLENS_GUIDE.md).

---

## 1. Before the presentation (checklist)

Run these in a PowerShell terminal opened in the `publens-ws3` folder.

| When | Command | Why |
|---|---|---|
| Day before | `uv run publens doctor` | every line should start with `OK` |
| Day before | `uv run publens warmup` | runs the featured questions (and 3 plain-language ones) once, so in the demo the re-ranking and the AI overview come from cache instantly, even if TAMU is slow. Uses TAMU tokens (~20K per question); the allowance resets 6–7 p.m. |
| Before you present | `uv run publens serve` | opens http://127.0.0.1:8000 (models load in ~10 s) |
| Before you present | open https://pubmed.ncbi.nlm.nih.gov in a second browser tab | for the side-by-side comparison |
| Before you present | browser zoom 110–125%, light theme (moon icon toggles) | readable on a projector |

With the final dataset from your teammate, add `--corpus corpora/bioasq_final` to `doctor`,
`warmup` and `serve` (or set it once in `configs/publens.toml`). To feature your own questions
on the home page, put a `demo_questions.json` file in that corpus folder:
`[{"question": "...", "qid": "...", "note": "why it is a good example"}]` (qid optional).

## 2. Run of show (about 6 minutes)

**1. The home page (20 s).** "PubLens searches a corpus of PubMed abstracts with a four-stage
retrieval pipeline and writes an answer in which every sentence is checked against the abstract it
cites." Point at the corpus line (4,429 abstracts, 100 benchmark questions with expert labels).

**2. Ask a featured question: the "bonding hormone" one (60 s).** Click its chip. After
`warmup` it answers instantly from cache.
- The ↑/↓ arrows show how far the cross-encoder moved each result from its fused (RRF) rank.
  "The cross-encoder reads the question and each abstract together."
- Point out that the answer, oxytocin, is not a word in the question: keyword search alone cannot
  rely on it; MedCPT matches meaning. The overview says so in 5 sentences, all verified ✓.

**2b. The pipeline working live (45 s).** Ask something that has not been asked before: a
question from the audience, or a plain-language example the warmup skipped, such as "Is exercise
helpful for reducing symptoms of depression?". Now every stage is visible: the fused BM25 + MedCPT
list appears at once with a "re-reading the top 20" banner, the list re-orders ~5 s later, the
overview draft appears greyed out, and each sentence then gets its verdict (✓ supported,
! not supported, ✗ contradicted) while the timer runs (~20 s). (Benchmark questions re-rank
instantly on this corpus because `publens eval` already cached their cross-encoder scores.)

**3. Same question on PubMed (30 s).** Paste it into the PubMed tab: **no results**. Back in
PubLens, the "PubMed side by side" panel shows the same live answer and how PubMed translated the
query. "PubMed requires every mapped term to match, so a question typed the way people ask it
often returns nothing. PubLens accepts the question as asked."

**4. Trust: hover and click a citation (45 s).** Hover a citation number: the tooltip shows the
abstract's title and the judge's one-line reason. Click it: the page jumps to that abstract, with
the query terms highlighted. Open "Show verification details" for the per-citation table.

**5. Why this ranking (45 s).** Click "Why rank 1?" on the top result: its rank in BM25, MedCPT,
RRF and the cross-encoder, explained in a sentence. Open the "Compare retrievers" tab: the four
stages' top 10 side by side with ★ gold articles. The Benchmark card shows gold articles in the
top 10 and nDCG@10 per retriever for this question.

**6. Baselines live (30 s).** Settings → Retrieval method → "BM25 only" → Apply. For 4 of the 6
featured questions BM25 alone puts fewer gold articles in the top 10 (for example LY450139: 5
instead of 7). Switch back to "PubLens".

**7. A plain-language question (45 s).** Click "Can taking metformin lower the risk of colon
cancer in people with diabetes?" (under Plain-language questions). PubMed finds only 5 articles
for it as typed; PubLens returns a full ranked list and a cited answer, and a "Studies disagree"
badge appears when the answer says the evidence conflicts. These lay questions have no gold
labels; they show the everyday use case. (`publens warmup` pre-runs this one and the next two.)

**7b. The judge catching a subtle error (45 s).** Click "Is vitamin D supplementation effective
at preventing fractures in older adults?". The answer is flagged "Studies disagree", and one
sentence is underlined in amber with a "!" (4/5 verified). Hover the "!": the judge explains that
the sentence merges two findings, no fracture reduction with vitamin D3 and a higher hip-fracture
risk in women reported for vitamin D in general, into a claim neither abstract states on its own.
"The overview does not hide a weak sentence; it shows the reader exactly where to be careful."

**8. How it works (45 s).** Click "How it works": the pipeline diagram, WS2's comparison table
(why this pipeline), this corpus's evaluation, and WS3's verification numbers.

**Good featured questions** (chips on the home page; notes on hover):

| Featured question | What it shows |
|---|---|
| the "bonding hormone" | answer not in the question; PubMed: 0 results; PubLens nDCG@10 1.00 vs BM25 0.74 |
| the drug code-named LY450139 | WS3 report's worked example; PubMed: 0 results; 7 gold in top 10 vs BM25 5 |
| mechanism of action of nipocalimab | recent drug; PubMed: 0 results; nDCG@10 1.00 vs BM25 0.58 |
| origin of the MCF-7 cell line | PubMed: 0 results; all 4 gold articles in the top 10 |
| vorinostat for glioblastoma | expert answer is No; the overview reaches the same conclusion |
| interferons as defensive proteins | PubMed: 9,725 results, none of the 4 gold in its top 10 |

**If something goes wrong:**

| Problem | What to do |
|---|---|
| Overview fails or hangs (TAMU's Gemini busy) | Settings → Overview models → "TAMU AI Chat · Claude Sonnet 5 + GPT-5.5 judge" |
| TAMU itself down | Settings → Overview models → Google AI Studio (free tier, may be busy) or Offline demo |
| No internet | search works fully offline (models and indexes are local) and warmed-up questions still show their overviews from cache; new questions need the offline profile for an overview, and the PubMed panel needs the network |
| A new question is slow | expected: ~5 s re-ranking + ~20 s overview on this CPU; talk through the streaming steps |
| Laptop very slow | Settings → Cross-encoder depth 10 |

## 3. Numbers to know

**Why this retrieval pipeline** (WS2, NFCorpus slice: 1,000 docs, 12 queries, re-ranking all candidates):

| | nDCG@10 | MRR@10 | Recall@100 |
|---|---:|---:|---:|
| BM25 | 0.294 | 0.417 | 0.540 |
| MedCPT | 0.341 | 0.412 | 0.393 |
| RRF | 0.328 | 0.403 | 0.346 |
| **BM25 + MedCPT → RRF → cross-encoder** | **0.382** | **0.549** | 0.384 |

**On the demo corpus** (100 BioASQ questions, 4,429 abstracts, live setting: cross-encoder re-ranks the top 20):

| | nDCG@10 | MRR@10 | Recall@100 | P@10 |
|---|---:|---:|---:|---:|
| BM25 | 0.920 | 0.965 | 0.994 | 0.534 |
| MedCPT | 0.829 | 0.895 | 0.952 | 0.487 |
| RRF | 0.923 | 0.951 | 0.997 | 0.538 |
| **PubLens** | **0.952** | **0.970** | **0.997** | **0.554** |

Per question: PubLens beats the best single retriever on 22 questions, ties on 68, loses on 10.

**WS2's table reproduced with PubLens** (same slice rebuilt with WS2's own script, every
candidate re-scored): MedCPT, RRF and the chosen cross-encoder pipeline match to five decimals
(0.38228 / 0.54861 / 0.38375). Only BM25's Recall@100 differs (0.259 vs WS2's 0.540): an artifact
of how tied zero scores were ordered when WS2 scored BM25 alone (details in the Q&A below).

**AI overview (WS3 report, 50 BioASQ questions):** 96.0% of sentences supported by their
citations; 0 invented PMIDs in 398 citations; 86% of answers agree with the BioASQ expert answer
(Claude Opus 5 as grader); yes/no accuracy 0.92; judge self-check 10/10 (word overlap: 6/10).

**Speed on this laptop (CPU only):** BM25 ~2 ms, MedCPT ~50 ms, RRF ~1 ms, cross-encoder ~4–5 s
for 20 abstracts (instant when cached); AI overview ~20 s live (~17 s writing, ~5 s verifying),
instant when cached. Index build: 4,429 abstracts in 11 minutes (one time).

## 4. Questions the professor may ask

**What exactly is PubLens?** A search engine over PubMed abstracts that ranks with a hybrid
four-stage pipeline and adds an AI overview whose every sentence cites an abstract and is checked
by a second model. The point is answers a reader can trust and verify in one click.

**Why this retrieval pipeline and not just one model?** WS2 compared BM25, MedCPT, their RRF
fusion and fusion + cross-encoder re-ranking. The full chain was best on nDCG@10 (0.382 vs 0.294
for BM25) and MRR@10 (0.549 vs 0.417). On our BioASQ demo corpus it is again best on every metric.
The two first-stage retrievers fail differently: BM25 is precise on exact names (genes, drug
codes), MedCPT on meaning (the "bonding hormone" question never says oxytocin). Notably BM25 beat
MedCPT on BioASQ while MedCPT beat BM25 on NFCorpus; the combined pipeline was best on both, which
is the robustness we want.

**Why RRF instead of adding the scores?** BM25 scores are unbounded and query-dependent; MedCPT
gives cosine similarities. Adding them needs per-query calibration. RRF uses only ranks, has one
parameter (k = 60, the standard value from Cormack et al. 2009) and keeps documents that only one
retriever found.

**Why does BM25 have the best Recall@100 in WS2's table (0.540)?** It is an artifact, which we
found while reproducing the table. NFCorpus queries are two or three words, so for most queries
600–1,000 of the 1,000 documents get a BM25 score of exactly 0, and their order is arbitrary.
WS2's evaluation scored BM25 in its raw `argpartition` order, which happens to put the relevant
documents first, because the slice builder places 319 of the 324 relevant documents in the
second half of the file. Scoring WS2's own BM25 run with ties ordered by document id gives
Recall@100 = 0.259, the lowest of all four stages; with their order it gives their 0.540. The
fused and re-ranked stages were unaffected (WS2 sorted ties by id before fusion), which is why our
re-run matches their numbers for MedCPT, RRF and the cross-encoder to five decimals. Beyond the
artifact: we optimise early precision (nDCG@10, MRR@10) because readers and the LLM use the top
results (the overview reads the top 8), and in the live configuration the cross-encoder only
re-orders the top 20, so Recall@100 equals RRF's.

**Why re-rank only the top 20 live, when WS2 re-ranked everything?** Cost: one BERT pass per
candidate, ~4.7 per second on this laptop's CPU. WS2's full-depth run took 2.7 hours for 12
queries. Top 20 takes ~4 s, the UI shows the fused list meanwhile, and scores are cached. The
depth is a setting (10–100); with a GPU, 100+ is interactive. The demo-corpus evaluation above
was run at the live depth, so it measures exactly what we demo.

**How do you know the product runs the same method WS2 evaluated?** Same libraries and
parameters, and tests that import WS2's own scripts (`isr_publens-main/bm25.py`, `rrf.py`,
`cross_encoder.py`) and check identical rankings and scores. We also rebuilt WS2's NFCorpus slice
with their `dataset_slice.py` and re-ran their full evaluation with PubLens: MedCPT, RRF and the
cross-encoder pipeline reproduce their numbers to five decimals (section 3).

**What is MedCPT?** NCBI's biomedical retriever (Jin et al., Bioinformatics 2023): a query
encoder and an article encoder trained contrastively on 255 million query–article pairs from
PubMed search logs, plus a cross-encoder trained to re-rank. It is the state of the art for
zero-shot biomedical retrieval and fits a laptop (BERT-base size).

**What does the BM25 "max + 0.5 × min" mean?** Title and abstract are scored separately; the
document gets the better field's score plus half of the other. It is Lucene's dis_max with
tie_breaker 0.5: a match in either field counts fully, matches in both get a bonus.

**How does the overview avoid hallucinations?** Four layers: (1) the prompt allows only the 8
given abstracts and lists the allowed PMIDs; (2) structured JSON output with PMIDs per sentence;
(3) Check 1 drops any cited PMID that was not given; (4) Check 2: a judge LLM from a different
model family reads each cited abstract and labels the sentence supported, not supported or
contradicted, strictly (population, intervention, outcome, effect direction and size, certainty
must all match). The UI shows every verdict and reason, so nothing is hidden.

**Why a different model family for the judge?** A model checking its own output tends to share its
blind spots and to favour its own wording. Gemini writes, GPT-5.5 judges.

**How good is the judge?** 10/10 on a hand-made self-check (word overlap: 6/10), and its verdicts
were reviewed by hand. The blind human audit (150 pairs, 2 annotators) is the remaining
validation step; it is designed and scripted (`ws3 audit-export`).

**Is the comparison with PubMed fair?** PubMed searches all of its 37+ million records; PubLens searches
our corpus, so we do not claim better coverage. What the comparison shows is query
understanding and answer quality: PubMed expects keywords and Boolean logic, and a question typed
as people ask it often returns nothing (5 of our 6 featured questions). An expert could rewrite the
query into keywords; PubLens removes that step, ranks by meaning, and adds a verified summary.

**Why is the demo corpus so small, and are the scores inflated?** Encoding every abstract with
MedCPT costs ~0.15 s on this CPU, so 4,429 abstracts took 11 minutes. The corpus is
gold-preserving (all expert-chosen articles are included) and the distractors come from other
questions, so absolute scores are high and recall is optimistic. The relative order of the
pipelines is the meaningful result, and it agrees with WS2's harder NFCorpus result.

**How would this scale to all of PubMed?** BM25 on Pyserini or Elasticsearch; NCBI publishes
MedCPT embeddings for all of PubMed, searchable with a FAISS IVF/HNSW index; the cross-encoder on a
GPU for the top 50–100; caching of popular questions. The pipeline code would not change.

**How long does a query take?** Retrieval ~5 s for a new question (almost all of it the
cross-encoder), the overview ~20 s; repeated questions are instant thanks to caching.

**What are the limitations?** Small corpus; CPU latency; LLM judge not yet audited against people;
BioASQ gold lists are incomplete (unlabelled relevant articles count as misses); GPT-5.5 runs at
temperature 1 (cached answers keep the demo stable); English only; abstracts, not full text.

**What did each team member build?** WS2 (teammate): the retrieval experiments and the comparison
that selected the pipeline (`isr_publens-main/`). WS3: the cited overview, the citation check and
the LLM judge (`src/publens_ws3/`). The product (`src/publens/`): the pipeline turned into a
reusable engine, the integration with WS3, the web UI, the CLI, the evaluation tooling and the
dataset loader.

**What would you do next?** Run the human audit of the judge; prompt v2 for list questions and
over-citation (from the WS3 report); a GPU for deeper re-ranking; the full BioASQ subset and a
larger corpus; date filters by publication year already exist and could support time-sliced
evaluation.
