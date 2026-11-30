# PubLens: product guide

How the PubLens prototype is built, how to run it, how to swap in the final BioASQ dataset, and
the reasoning behind each design decision. For the live-demo run-of-show and likely questions
from the professor, see [DEMO_AND_QA.md](DEMO_AND_QA.md).

---

## 1. What PubLens does

A user types a biomedical question in plain language. PubLens:

1. **Retrieves** the most relevant PubMed abstracts with the retrieval pipeline that scored best
   in WS2's comparison: BM25 and MedCPT run in parallel, their rankings are fused with reciprocal
   rank fusion (RRF), and the MedCPT cross-encoder re-reads the top candidates with the question.
2. **Answers** with a short AI overview (WS3): an LLM writes 3–6 sentences using only the top 8
   abstracts, citing a PMID for every sentence.
3. **Verifies** every sentence: Check 1 drops citations to abstracts the LLM was not given;
   Check 2 has a second LLM, from a different model family, read each cited abstract and decide
   whether it supports the sentence (supported / not supported / contradicted, with a reason).
4. **Explains** itself: each result shows its rank in every retrieval stage, benchmark questions
   show the expert gold articles and per-retriever scores, and a side panel shows what PubMed's own
   search returns for the same question.

```
                         ┌──────────── PubLens search (WS2's best pipeline) ────────────┐
 question ──┬──► BM25 (bm25s, title+abstract)     top 1000 ─┐                            │
            │                                               ├─► RRF (k=60) ─► top 20 ─► MedCPT cross-encoder
            └──► MedCPT dense (query/article enc.) top 1000 ─┘                            │
                         └────────────────────────────────────────────────────────────────┘
                                                   │ top 8 abstracts
                         ┌──────────── verified AI overview (WS3) ───────────────────────┐
                         │ generator LLM (Gemini 3.5 Flash) → JSON sentences + PMIDs      │
                         │ Check 1: cited PMID ∈ the 8 given?   (drop otherwise)          │
                         │ Check 2: judge LLM (GPT-5.5) reads each cited abstract         │
                         └────────────────────────────────────────────────────────────────┘
```

## 2. Repository layout

```
publens-ws3/
  src/publens/                 THE PRODUCT (new)
    retrieval/
      bm25.py                  stage 1a: BM25 (identical settings to WS2's bm25.py)
      dense.py                 stage 1b: MedCPT encoders + FAISS (as WS2's medcpt.py)
      fusion.py                stage 2: reciprocal rank fusion (as WS2's rrf.py)
      rerank.py                stage 3: MedCPT cross-encoder (as WS2's cross_encoder.py) + score cache
      engine.py                the four stages behind one search() call, with per-stage provenance
      index.py                 builds/validates/loads the on-disk indexes (fingerprinted)
      models.py                device/threads, loads models from the local Hugging Face cache
    corpus.py                  loads a corpus folder (WS2 slice, BEIR, BioASQ layouts)
    build_corpus.py            BioASQ questions + PubMed abstracts -> corpus folder
    pubmed.py                  PubMed E-utilities: rich records + live "side by side" comparison
    service.py                 corpus + engine + overview profiles (used by API and CLI)
    api.py                     FastAPI: JSON + Server-Sent Events
    evaluation.py, metrics.py  per-stage retrieval evaluation (nDCG@10, MRR@10, Recall@100, ...)
    settings.py, cli.py        configs/publens.toml and the `publens` command
    web/                       the UI (index.html, app.js, styles.css): no build step, no CDN
  src/publens_ws3/             WS3: AI overview + citation check + LLM judge (existing)
  isr_publens-main/            WS2: the teammate's retrieval experiments (unchanged)
  configs/publens.toml         product settings; configs/default.toml etc. = WS3 LLM settings
  corpora/<name>/              corpus folders (git-ignored: BioASQ data is not redistributable)
  indexes/<name>/              built indexes (git-ignored)
  data/reference/metrics.json  WS2 + WS3 headline numbers shown in the app
  tests/test_publens.py        product tests, incl. parity tests against WS2's own scripts
```

## 3. Running it (Windows, uv)

All commands run from the repository folder (`publens-ws3`). First time only:

```powershell
uv sync --extra dev          # installs everything (PyTorch CPU, transformers, faiss, bm25s, FastAPI)
uv run publens models        # downloads the 3 MedCPT models (~1.3 GB, once)
uv run publens doctor        # checks Python, models, corpus, indexes and API keys
```

Every time:

```powershell
uv run publens serve         # opens http://127.0.0.1:8000 in your browser
```

`serve` builds missing indexes itself (the page shows progress), so swapping the dataset needs
no extra step. Stop it with Ctrl+C.

Other commands:

| Command | What it does |
|---|---|
| `uv run publens search "question"` | ranked results in the terminal, with each stage's rank |
| `uv run publens ask "question"` | search + verified AI overview in the terminal |
| `uv run publens index [--rebuild]` | build or refresh the indexes explicitly |
| `uv run publens eval [--depth 20\|100\|all]` | per-stage metrics on the corpus's benchmark questions |
| `uv run publens warmup [--n 8]` | run demo questions once so the live demo answers from cache |
| `uv run publens build-corpus --bioasq FILE --out corpora/NAME` | corpus folder from BioASQ + PubMed |
| `uv run pytest` | all tests (offline, no models needed) |

Common options: `--corpus corpora/NAME`, `--profile tamu|tamu_claude|gemini|offline`, `--port 8001`,
`--rerank-depth 30`, `--precision bf16`. Every option is also in `configs/publens.toml`.

## 4. Data: the corpus folder (and how to swap in the final BioASQ subset)

A corpus is a folder. PubLens reads the **same files WS2's `dataset_slice.py` writes**, so the
teammate's final BioASQ subset drops in unchanged:

```
corpora/<name>/
  documents.jsonl   required  {"doc_id": "12345", "title": "...", "text": "abstract..."} per line
  queries.json      optional  {"<qid>": "question text", ...}
  qrels.json        optional  {"<qid>": {"<doc_id>": 1, ...}, ...}      grade > 0 = relevant
  questions.json    optional  BioASQ questions: adds expert answers + question types in the UI
  manifest.json     optional  shown on the "How it works" page
  demo_questions.json optional  [{"question", "qid", "note"}]: "Featured" chips on the home page,
                              and the default list for `publens warmup`
```

Also accepted without conversion: BEIR layout (`corpus.jsonl` with `_id`, `queries.jsonl`,
`qrels/test.tsv`), TREC qrels, JSON arrays, field aliases (`pmid`/`_id`/`id`, `abstract`), and
a raw BioASQ questions file (queries and qrels are derived from its gold documents). Extra fields
(`year`, `journal`, `authors`, `mesh`, `publication_types`, `doi`) are shown in the UI when present.

**To use the final dataset from your teammate:**

1. Put the folder at `corpora/bioasq_final/` (any name works).
2. Run it: `uv run publens serve --corpus corpora/bioasq_final`
   (or set `path = "corpora/bioasq_final"` under `[corpus]` in `configs/publens.toml` so plain
   `uv run publens serve` uses it).
3. The first start builds the indexes: BM25 takes seconds; MedCPT encodes ~6 abstracts/s on this
   laptop (1,000 documents ≈ 3 min, 5,000 ≈ 13 min). It resumes if interrupted. Later starts load
   in seconds. Changing the files triggers an automatic rebuild (the index stores a fingerprint).
4. Optional: `uv run publens eval --corpus corpora/bioasq_final --depth all` for the final
   retrieval table (`--depth all` = re-rank every fused candidate, exactly WS2's setting).
5. Optional, for the demo: pick good questions from the evaluation (per-question numbers are in
   `results/retrieval/bioasq_final/latest.json` under `per_query`), list them in
   `corpora/bioasq_final/demo_questions.json`, then `uv run publens warmup --corpus corpora/bioasq_final`.

`uv run publens doctor --corpus ...` prints notes about the data, for example queries without
qrels, or relevant documents in the qrels that are missing from `documents.jsonl`.

If the teammate gives you only BioASQ questions (gold PMIDs but no abstracts), fetch the
abstracts first: `uv run publens build-corpus --bioasq their_file.json --questions their_file.json --out corpora/bioasq_final --background 0`.
Document ids that are not PMIDs (NFCorpus uses `MED-10`) work too: the overview gives the LLM
temporary numeric ids and maps them back.

### The demo corpus shipped now (`corpora/bioasq_demo`)

Built with `build-corpus` from the local BioASQ Task B file (`training14b.json`):

| Part | Documents | Purpose |
|---|---:|---|
| Gold articles of 100 benchmark questions (WS3's `ws3_test50` + `dev` 50) | 1,132 | queries + qrels: gold labels and metrics in the UI |
| Gold articles of other, randomly chosen BioASQ questions (seed 42) | 2,998 | realistic biomedical distractors |
| PubMed Best Match top 30 for the 10 plain-language dev questions | 299 | lay demo questions (metformin, aspirin, statins…) |
| **Total** (abstracts from PubMed E-utilities) | **4,429** | 1964–2026 |

Rebuild it with:
`uv run publens build-corpus --bioasq data/bioasq/raw/training14b.json --questions data/bioasq/ws3_test50.json data/bioasq/dev.json --background 3000 --topics data/dev_questions.json --out corpora/bioasq_demo --name "BioASQ demo corpus"`

The teammate's NFCorpus slice is also available as `corpora/nfcorpus_1000` (created with their own
`dataset_slice.py --documents 1000`): `uv run publens serve --corpus corpora/nfcorpus_1000`.

## 5. The retrieval pipeline in detail

Every parameter matches WS2's evaluated scripts in `isr_publens-main/`. Tests in
`tests/test_publens.py` import those scripts and check identical output.

| Stage | Implementation | Parameters | Why |
|---|---|---|---|
| BM25 | `bm25s`, Lucene variant; English stopwords; PyStemmer English stemmer; token pattern `(?u)\b\w+\b` | k1 = 1.2, b = 0.75; title and abstract indexed separately, score = max(title, abstract) + 0.5 × min(title, abstract) | Exact-term matching (gene/drug names, abbreviations). The field combination is Lucene's *dis_max with tie_breaker 0.5*: a match in either field counts fully, both fields earn a bonus. |
| MedCPT dense | `ncbi/MedCPT-Query-Encoder` (max 64 tokens) and `ncbi/MedCPT-Article-Encoder` (title, abstract; max 512); [CLS] vector, L2-normalised; FAISS `IndexFlatIP` (exact cosine) | top 1,000 | Meaning-level matching when the words differ. MedCPT (Jin et al., Bioinformatics 2023) was trained contrastively on 255M PubMed search-log query–article pairs. |
| RRF | Σ 1 / (k + rank) over both lists; ties by doc id | k = 60, all fused candidates kept | Combines rankings without calibrating BM25's unbounded scores against cosine similarity (Cormack et al., SIGIR 2009). A document found by only one retriever stays a candidate. |
| Cross-encoder | `ncbi/MedCPT-Cross-Encoder`: "[CLS] question [SEP] title abstract [SEP]" (max 512) → relevance logit | live: top 20 fused; eval: 20, 100 or all | Reads question and abstract together (full cross-attention), the most accurate stage, but one BERT pass per candidate. |

**Why this pipeline** (WS2's comparison, NFCorpus slice, 1,000 docs, 12 queries):

| Pipeline | nDCG@10 | MRR@10 | Recall@100 |
|---|---:|---:|---:|
| BM25 | 0.29358 | 0.41667 | **0.53968** |
| MedCPT | 0.34056 | 0.41204 | 0.39267 |
| RRF | 0.32753 | 0.40278 | 0.34609 |
| **BM25 + MedCPT → RRF → cross-encoder** | **0.38228** | **0.54861** | 0.38375 |

The full chain is best on both early-precision metrics (+30% nDCG@10 and +32% MRR@10 over
BM25). Early precision is what matters here: readers look at the first results, and the AI
overview is written from the top 8.

**Live re-ranking depth (20) vs WS2's (all).** The cross-encoder runs at ~4.7 question–abstract
pairs per second on this laptop's CPU (Ryzen AI 7, 12 threads). Re-scoring 20 candidates takes
~4 s; WS2 re-scored all 1,000 per query (their run took 2.7 hours for 12 queries). The UI shows
fused results immediately, then re-orders them when the cross-encoder finishes, and every score is
cached on disk, so repeated questions are instant. Depth is adjustable in Settings (10–100) and
in `configs/publens.toml`; with a GPU, 100+ is interactive.

**Precision.** fp32, exactly as evaluated. bf16 autocast was ~1.4× faster with the same top 10
on our test queries (`precision = "bf16"`); int8 dynamic quantization was ~2.4× faster but changed
the top 10 (4/10 overlap on one query), so it was rejected.

**Engineering details that matter for a laptop demo:** length-sorted batching (less padding,
~30% faster encoding), all logical CPU threads (+50% over PyTorch's default here), models loaded
from the local cache with no network calls, resumable index building (checkpoint every 256
documents), a fingerprinted index (stale indexes are rebuilt automatically), and an on-disk
cross-encoder score cache.

## 6. The AI overview (WS3) inside the product

The top 8 re-ranked abstracts go to `publens_ws3.OverviewPipeline` unchanged, with one additive
hook: `run(..., on_event=...)` reports progress so the UI can stream it (Server-Sent Events):
`generating` → `draft` (sentences shown greyed out) → `verifying` → `done` (verdicts appear).

| Profile | Generator | Judge | Needs |
|---|---|---|---|
| `tamu` (default) | Gemini 3.5 Flash | GPT-5.5 | `LLM_API_KEY` (TAMU AI Chat); the configuration evaluated in WS3 |
| `tamu_claude` | Claude Sonnet 5 | GPT-5.5 | `LLM_API_KEY`; fallback if TAMU's Gemini is busy (tested: 6/6 supported, 23 s) |
| `gemini` | Gemini 3.5 Flash | Gemini Flash | `GEMINI_API_KEY` (Google AI Studio free tier; returned HTTP 503 "high demand" during testing, so it is the third choice) |
| `offline` | extractive mock | word-overlap mock | nothing; for no-network emergencies |

Profiles are defined in `configs/publens.toml` and point at the WS3 config files, which stay the
single source of truth for prompts, models and the judge. Every LLM reply is cached on disk
(`cache/llm`, `cache/judge`), so a question asked before is answered instantly and identically.
Live, an overview takes ~15–25 s (measured: 17 s writing, 5 s verifying 5 citations).

## 7. The user interface

| Element | What it shows | Why it is there |
|---|---|---|
| Home page | search box; featured demo questions (`demo_questions.json`), benchmark questions with their type, 🎲 random benchmark question, plain-language examples | one click to a good demo |
| AI overview card | sentences with citation chips [n] (= result rank) and a ✓ / ! / ✗ verdict; "5/5 sentences verified"; hover = judge's reason; click = jump to the abstract; "Show verification details" = per-citation table | the trust story: every claim is traceable and checked |
| Progressive results | fused BM25 + MedCPT list first, then the cross-encoder's order with ↑/↓ movement | shows the reranker at work, keeps the UI responsive |
| Result card | title (links to PubMed), authors, journal, year, PMID, highlighted snippet, full structured abstract, "Cited in overview", "★ Gold article" | familiar PubMed-like reading experience |
| "Why rank N?" | the document's rank and score in BM25, MedCPT, RRF and the cross-encoder, explained in words | explainable retrieval |
| Compare retrievers tab | the top 10 of each stage side by side, gold articles highlighted | the WS2 result, visible on one question |
| Search pipeline card | time and candidate count per stage; cached or live | performance transparency |
| Benchmark card | for BioASQ questions: gold articles in the top 10 and nDCG@10 per retriever | per-question evaluation, live |
| BioASQ expert answer | the reference answer (collapsed) | compare the AI overview with experts |
| PubMed side by side | PubMed's own Best Match top 10 for the same text (live from NCBI, cached), total count, query translation, gold hits | the comparison the presentation makes |
| Settings | retrieval method (PubLens / Hybrid / MedCPT / BM25), cross-encoder depth, result count, year filter, overview on/off, model profile, abstracts given to the LLM | run the baselines live |
| How it works | pipeline diagram, WS2 table, this corpus's evaluation, WS3 numbers, running configuration | a slide inside the app |

Keyboard: `/` focuses the search box, `Esc` closes panels. Light and dark themes. Works at phone
width. Interactive API docs at `/api/docs`.

## 8. Evaluation

`uv run publens eval` scores every stage on the corpus's benchmark questions and writes
`results/retrieval/<corpus>/` (JSON, Markdown, one TREC run file per stage). The latest run also
appears on the app's "How it works" page. Metrics follow ranx's defaults, as WS2's
`pipeline.py` reported them (our implementation is checked against ranx in the tests):
nDCG@10 with linear gain, MRR@10, Recall@100, plus P@10 and Recall@10; relevant = grade ≥ 1.

**Demo corpus** (`uv run publens eval`; 100 BioASQ questions, 4,429 abstracts, 1,132 relevant;
live setting: the cross-encoder re-ranks the top 20; 440 s on this laptop):

| Pipeline | nDCG@10 | MRR@10 | Recall@100 | P@10 | Recall@10 |
|---|---:|---:|---:|---:|---:|
| BM25 | 0.91956 | 0.96533 | 0.99367 | 0.53400 | 0.79229 |
| MedCPT | 0.82896 | 0.89533 | 0.95245 | 0.48700 | 0.68951 |
| RRF | 0.92266 | 0.95083 | 0.99717 | 0.53800 | 0.79397 |
| **PubLens (RRF → cross-encoder, top 20)** | **0.95182** | **0.97000** | **0.99717** | **0.55400** | **0.81260** |

The full pipeline is best on every metric. Per question it beats the best single retriever on
22 of 100 questions, ties on 68 and loses on 10. Absolute scores are high because the corpus is
gold-preserving and its distractors come from unrelated questions; the ranking of the pipelines is
the meaningful part. Interesting contrast with WS2's result: here BM25 beats MedCPT (BioASQ
questions are full of exact names), on NFCorpus MedCPT beat BM25; the hybrid with re-ranking was
best on both, which is why it is the product's method.

**Reproduction of WS2's table.** WS2's own `dataset_slice.py --documents 1000` rebuilt the exact
slice their table came from (1,000 documents, 12 queries, 324 relevant, 370 qrels), and
`uv run publens eval --corpus corpora/nfcorpus_1000 --depth all` re-ran it with PubLens,
re-scoring every fused candidate as WS2 did (12,000 cross-encoder passes, 40 min):

| Pipeline | WS2's table: nDCG@10 / MRR@10 / Recall@100 | PubLens re-run |
|---|---|---|
| MedCPT | 0.34056 / 0.41204 / 0.39267 | **0.34056 / 0.41204 / 0.39267** |
| RRF | 0.32753 / 0.40278 / 0.34609 | **0.32753 / 0.40278 / 0.34609** |
| Cross-encoder (chosen pipeline) | 0.38228 / 0.54861 / 0.38375 | **0.38228 / 0.54861 / 0.38375** |
| BM25 | 0.29358 / 0.41667 / 0.53968 | 0.29888 / 0.41667 / 0.25862 |

The chosen pipeline and every stage it uses reproduce to five decimals. The BM25 row differs,
and only in how *ties* are ordered when it is scored on its own. NFCorpus queries are a few
words ("deafness", "DHA"), so for most queries 600–1,000 of the 1,000 documents score exactly 0
(for two queries, all of them). WS2's `pipeline.py` scored BM25 in its raw `argpartition` order,
which reverses ties; because their slice builder fills background documents from the *start* of
the corpus, 319 of the 324 relevant documents sit in the second half of `documents.jsonl`, and
the reversed tie order puts them near the top by accident. Scoring WS2's own BM25 run with ranx
both ways gives exactly their numbers (0.29358 / 0.41667 / 0.53968) with their tie order and
exactly ours (0.29888 / 0.41667 / 0.25862) with ties ordered by document id. So BM25's high
Recall@100 in WS2's table is an artifact; with neutral tie-breaking BM25 has the *lowest*
Recall@100, below MedCPT, RRF and the cross-encoder. RRF and the cross-encoder were never affected:
WS2 re-sorted ties by document id before fusion (`run_utils.write_run`), exactly as PubLens does.

For the final BioASQ subset, run `uv run publens eval --corpus corpora/<name> --depth all` (WS2's
exact protocol: every fused candidate re-scored) and, for the live setting, `--depth 20`.

## 9. Configuration reference (`configs/publens.toml`)

| Key | Default | Meaning |
|---|---|---|
| `corpus.path` | `corpora/bioasq_demo` | active corpus folder (`--corpus`, `PUBLENS_CORPUS`) |
| `retrieval.first_stage_depth` | 1000 | candidates from BM25 and from MedCPT |
| `retrieval.rrf_k` | 60 | RRF constant |
| `retrieval.rerank_depth` | 20 | fused candidates the cross-encoder re-scores (`--rerank-depth`) |
| `retrieval.results` | 20 | results returned |
| `retrieval.precision` | fp32 | fp32 or bf16 |
| `retrieval.threads` | 0 | CPU threads; 0 = all logical cores |
| `overview.profile` | tamu | tamu, tamu_claude, gemini or offline (`--profile`) |
| `overview.top_k` | 8 | abstracts given to the LLM |
| `app.port` | 8000 | web port (`--port`) |
| `app.pubmed_compare` | true | PubMed side-by-side panel |

API keys live in `.env` (git-ignored): `LLM_API_KEY` (TAMU), `GEMINI_API_KEY` (optional),
`NCBI_API_KEY` (optional, raises PubMed's rate limit).

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| Page says "PubLens is getting ready" for minutes | indexes are being built for a new corpus; the page shows progress. Or run `uv run publens index` first. |
| Overview error with HTTP 401/403 | `LLM_API_KEY` missing or wrong in `.env`; switch the profile to `gemini` or `offline` in Settings |
| Overview slow or "Empty reply" | TAMU busy or the model reasoned too long; retry, or use `configs/low_thinking.toml` in the profile |
| Port in use | `uv run publens serve --port 8001` |
| Search feels slow | lower the cross-encoder depth in Settings, or `--precision bf16`; run `uv run publens warmup` before the demo |
| PubMed panel says unreachable | no internet: everything else works offline (models, indexes and LLM replies are cached) |
| `OMP: Error #15` | already handled (`KMP_DUPLICATE_LIB_OK`); if it appears, set it in the shell |

## 11. Limitations and next steps

- **Corpus size.** The demo searches thousands of abstracts, not PubMed's 37+ million. Scaling:
  Pyserini/Elasticsearch for BM25, NCBI's precomputed MedCPT embeddings of all of PubMed with a
  FAISS IVF/HNSW index, and a GPU for the cross-encoder.
- **CPU latency.** The cross-encoder dominates (~0.2 s per candidate); a GPU or ONNX Runtime would
  make depth 100 interactive.
- **Gold-preserving corpora inflate recall.** Every gold article is guaranteed to be in the
  corpus; BioASQ gold lists are also incomplete (unlabelled relevant articles count as misses).
- **The judge is an LLM.** WS3's human audit is still pending (see WS3_REPORT.md).
- **Run-to-run variation.** GPT-5.5 runs at temperature 1; cached replies keep the demo stable.
