# PubLens WS3: cited AI overview + verification

WS3 writes a short answer to a biomedical question from the top PubMed abstracts and checks
every sentence:

- **Check 1:** every cited PMID must be one of the abstracts the LLM was given.
- **Check 2:** an NLI model (DeBERTa-v3) must find that the cited abstract entails the sentence.

The full explanation is in **[WS3_GUIDE.md](WS3_GUIDE.md)**: design, assumptions, runbook,
testing, metrics, experiments and report writing.

## Quick start (Windows or macOS/Linux, with uv)

```
uv sync --extra nli --extra dev
uv run pytest
```

Offline smoke test (no API key, no downloads; synthetic sample data):

```
uv run ws3 build-hits --questions data/sample/bioasq_sample.json --source gold --abstracts data/sample/abstracts.json --out hits/sample_gold.json
uv run ws3 run --config configs/offline_inject.toml --questions data/sample/bioasq_sample.json --hits hits/sample_gold.json --out results/smoke.jsonl --fresh
uv run ws3 show --results results/smoke.jsonl
```

Real setup: copy `.env.example` to `.env`, add your TAMU AI Chat key, then:

```
uv run ws3 llm-models
uv run ws3 llm-ping
uv run ws3 selfcheck
uv run ws3 prepare-bioasq --bioasq path/to/training14b.json
uv run ws3 build-hits --questions data/bioasq/ws3_test50.json --source gold --out hits/test50_gold.json
uv run ws3 run --questions data/bioasq/ws3_test50.json --hits hits/test50_gold.json --out results/test50_gold.jsonl
uv run ws3 metrics --results results/test50_gold.jsonl --questions data/bioasq/ws3_test50.json --out results/test50_gold_metrics
uv run ws3 audit-export --results results/test50_gold.jsonl --out audit
```

## Use from Python (for WS4)

```python
from publens_ws3 import overview

result = overview(question, hits)   # hits: [{"pmid", "title", "abstract", "year", "score"}, ...]
for s in result["sentences"]:
    print("OK " if s["supported"] else "?? ", s["text"], s["pmids"])
```

Output format: `schemas/overview.schema.json`. Example: `examples/overview_example.json`.

## Commands

| Command | What it does |
|---|---|
| `llm-ping`, `llm-models` | test the LLM connection / list model ids |
| `prepare-bioasq` | dev / test / WS3-test splits from a BioASQ file |
| `build-hits` | evidence per question: `gold`, `pubmed`, `trec` (WS2 run file), `search` (WS2 function) |
| `run` | generate + verify overviews (resumable, cached) |
| `ask`, `show` | one question / pretty-print results |
| `metrics`, `compare`, `sweep` | faithfulness metrics, experiment tables, threshold sensitivity |
| `selfcheck`, `snippet-test` | verifier sanity tests (hand-made cases; BioASQ snippets + perturbations) |
| `audit-export`, `audit-score` | blind human audit sheets; kappa, precision, recall |
| `audit-rescore` | score the same audited pairs with another verifier (bake-off) |
| `errors` | error-analysis sheet of unsupported sentences |

Every command accepts `--config FILE` and `--set section.key=value`.
