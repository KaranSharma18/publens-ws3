# PubLens: verified biomedical literature search

PubLens answers a biomedical question the way a careful researcher would. It finds the most
relevant PubMed abstracts with a four-stage retrieval pipeline, then writes a short answer in
which every sentence cites an abstract and a second model checks that the abstract really says it.

```
question ─┬─► BM25 (keywords)  ─┐
          └─► MedCPT (meaning) ─┴─► RRF fusion ─► MedCPT cross-encoder ─► ranked abstracts
                                                                              │ top 8
                       AI overview: LLM writes cited sentences ─► Check 1: citations exist
                                    ─► Check 2: judge LLM verifies each sentence ─► answer
```

- **Retrieval (WS2's best pipeline):** BM25 + MedCPT dense retrieval, fused with reciprocal rank
  fusion, re-ranked by the MedCPT cross-encoder. Best nDCG@10 and MRR@10 in WS2's comparison
  (0.382 / 0.549 vs 0.294 / 0.417 for BM25) and best on every metric on our BioASQ demo corpus.
- **AI overview (WS3):** Gemini 3.5 Flash writes 3–6 cited sentences from the top 8 abstracts;
  GPT-5.5 checks each sentence against each cited abstract (96% of sentences supported in the
  WS3 report).
- **Web app:** progressive results, streamed and verified overview, per-result ranking
  explanations, a retriever comparison view, gold labels and per-question metrics for benchmark
  questions, and a live "PubMed side by side" panel. Runs fully on a laptop CPU.

## Quick start (Windows, uv)

```powershell
uv sync --extra dev          # first time: installs everything
uv run publens models        # first time: downloads the MedCPT models (~1.3 GB)
uv run publens doctor        # checks models, corpus, indexes and API keys
uv run publens serve         # opens http://127.0.0.1:8000
```

API keys go in `.env` (copy `.env.example`): `LLM_API_KEY` for TAMU AI Chat. Without keys, pick
the offline profile in the app's Settings (or `--profile offline`).

On a fresh clone, `corpora/` is empty (BioASQ data is not redistributable). Recreate the demo
corpus from the BioASQ file (abstracts come from PubMed, ~1 minute) with the `build-corpus`
command in [PUBLENS_GUIDE.md §4](PUBLENS_GUIDE.md#the-demo-corpus-shipped-now-corporabioasq_demo).

## Use your own dataset

A corpus is a folder with `documents.jsonl` (+ optional `queries.json`, `qrels.json`,
`questions.json`): the same files the teammate's `dataset_slice.py` writes. Drop the final BioASQ
subset in `corpora/bioasq_final/` and run:

```powershell
uv run publens serve --corpus corpora/bioasq_final      # builds the indexes on first start
uv run publens eval --corpus corpora/bioasq_final --depth all   # retrieval table for the report
```

Details, accepted formats and timings: [PUBLENS_GUIDE.md §4](PUBLENS_GUIDE.md#4-data-the-corpus-folder-and-how-to-swap-in-the-final-bioasq-subset).

## Commands

| Command | What it does |
|---|---|
| `uv run publens serve` | the web app (`--corpus`, `--port`, `--profile tamu\|tamu_claude\|gemini\|offline`) |
| `uv run publens search "question"` | ranked results in the terminal, with each stage's rank |
| `uv run publens ask "question"` | search + verified AI overview in the terminal |
| `uv run publens index [--rebuild]` | build or refresh BM25 + MedCPT indexes |
| `uv run publens eval [--depth 20\|all]` | nDCG@10, MRR@10, Recall@100, P@10 per stage |
| `uv run publens warmup` | pre-run the demo questions so the live demo answers from cache |
| `uv run publens build-corpus ...` | corpus folder from BioASQ questions + PubMed abstracts |
| `uv run publens doctor` / `models` | health check / download the models |
| `uv run pytest` | the offline test suite, including parity tests against WS2's own scripts |

## Documentation

| File | Contents |
|---|---|
| [PUBLENS_GUIDE.md](PUBLENS_GUIDE.md) | architecture, every design decision, data formats, evaluation, configuration, troubleshooting |
| [DEMO_AND_QA.md](DEMO_AND_QA.md) | presentation checklist, run of show, numbers to know, likely questions with answers |
| [WS3_GUIDE.md](WS3_GUIDE.md), [WS3_REPORT.md](WS3_REPORT.md) | the AI overview and its verification in depth, with results |
| [isr_publens-main/PROJECT_DOCUMENTATION.md](isr_publens-main/PROJECT_DOCUMENTATION.md) | WS2's retrieval experiments |

## Repository layout

```
src/publens/        the product: retrieval engine, service, API, web UI, CLI, evaluation
src/publens_ws3/    WS3: cited overview, citation check, LLM judge (the `ws3` command)
isr_publens-main/   WS2: retrieval experiments that selected the pipeline
configs/            publens.toml (product) + WS3 LLM configs (default, gemini, offline, ...)
corpora/, indexes/  datasets and their indexes (git-ignored: BioASQ data is not redistributable)
tests/              pytest suite (offline)
```

## WS3 toolkit (`ws3` command)

The AI-overview workstream keeps its own command for experiments and evaluation on BioASQ:

| Command | What it does |
|---|---|
| `llm-ping`, `llm-models` | test the LLM connection / list model ids |
| `prepare-bioasq` | dev / test / WS3-test splits from a BioASQ file |
| `build-hits` | evidence per question: `gold`, `pubmed`, `trec`, `search` |
| `run` | generate + verify overviews (resumable, cached) |
| `report` | HTML page with every question, abstract, sentence and verdict |
| `grade`, `metrics`, `compare` | expert-answer grading, faithfulness metrics, experiment tables |
| `selfcheck`, `snippet-test`, `audit-export`, `audit-score` | judge validation |

Every `ws3` command accepts `--config FILE` and `--set section.key=value`. Configuration presets:
`configs/default.toml` (TAMU: Gemini generator + GPT-5.5 judge), `configs/gemini.toml` (free
Google AI Studio key), `configs/offline*.toml` (mock models, no network), `configs/ollama.toml`
(local open-weight generator). See [WS3_GUIDE.md](WS3_GUIDE.md) for the full runbook.
