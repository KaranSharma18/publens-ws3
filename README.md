# PubLens WS3: cited AI overviews with verified citations

PubLens WS3 answers a biomedical question with a short overview written from the top PubMed
abstracts, and then checks every sentence of that overview against the sources it cites.
The goal is an AI summary a reader can trust: each claim points to a real abstract, and a
separate model confirms that the abstract actually says it.

## How it works

```
question + top 8 abstracts (from retrieval, WS2)
        |
  1. Generate   an LLM writes 3-6 sentences, each citing [PMID]s, as JSON
  2. Check 1    every cited PMID must be one of the abstracts it was given (otherwise dropped)
  3. Check 2    a second LLM, the judge, reads each cited abstract and decides whether it
                supports the sentence: supported / not_supported / contradicted, with a reason
  4. (optional) repair: drop or rewrite unsupported sentences
        |
JSON for the UI (WS4): sentences, citations, supported yes/no, judge reasons, evidence
```

- **Generator:** Gemini 3.5 Flash. **Judge:** GPT-5.5. Both run through TAMU AI Chat's
  OpenAI-compatible API. The judge is deliberately a different model family from the generator,
  so it doesn't share the generator's blind spots.
- The judge is strict: a sentence counts as supported only if the population, intervention,
  outcome, direction and size of the effect, and the level of certainty all match the abstract.
  "Partly backed" or "not stated" counts as not supported.
- A sentence is supported if at least one of its citations supports it. If a sentence combines
  several studies, the cited abstracts are also judged together.
- **Correctness vs experts:** on BioASQ questions, `ws3 grade` has a third model, Claude Opus 5,
  compare each answer with the expert answer, and computes the BioASQ metrics (yes/no accuracy
  and macro-F1, factoid strict/lenient accuracy and MRR, list precision/recall/F1, ROUGE-2 and
  ROUGE-SU4 on ideal answers).
- Every LLM reply is cached on disk, so reruns are free and reproducible.

The full design, assumptions, runbook, metrics and experiments are in
**[WS3_GUIDE.md](WS3_GUIDE.md)**.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```
uv sync --extra dev
uv run pytest            # all tests run offline
```

Copy `.env.example` to `.env` and add your keys (`.env` is git-ignored):

```
LLM_API_KEY=sk-...       # TAMU AI Chat API key (generator and judge)
GEMINI_API_KEY=...       # optional: Google AI Studio key, only for configs/gemini.toml
NCBI_API_KEY=...         # optional: faster PubMed requests
```

**No TAMU access?** Add `--config configs/gemini.toml` to any command to run everything on a
free Google AI Studio key: Gemini 3.5 Flash writes the answers and Gemma 4 judges them.

## Run it

Check the connection and the judge:

```
uv run ws3 llm-models      # model ids your key can use
uv run ws3 llm-ping        # the generator answers
uv run ws3 selfcheck       # 10 hand-made cases for the judge (expect 10/10)
```

Answer the 10 built-in dev questions from live PubMed results:

```
uv run ws3 build-hits --questions data/dev_questions.json --source pubmed --out hits/dev_pubmed.json
uv run ws3 run --questions data/dev_questions.json --hits hits/dev_pubmed.json --out results/dev_pubmed.jsonl
uv run ws3 report --results results/dev_pubmed.jsonl --questions data/dev_questions.json
```

Offline smoke test (no keys, no network, synthetic data with planted mistakes):

```
uv run ws3 build-hits --questions data/sample/bioasq_sample.json --source gold --abstracts data/sample/abstracts.json --out hits/sample_gold.json
uv run ws3 run --config configs/offline_inject.toml --questions data/sample/bioasq_sample.json --hits hits/sample_gold.json --out results/smoke.jsonl --fresh
uv run ws3 report --results results/smoke.jsonl --questions data/sample/bioasq_sample.json
```

BioASQ evaluation (download Task B training data from participants-area.bioasq.org into
`data/bioasq/raw/`; it is git-ignored and must not be redistributed):

```
uv run ws3 prepare-bioasq --bioasq data/bioasq/raw/training14b.json --out data/bioasq
uv run ws3 build-hits --questions data/bioasq/ws3_test50.json --source gold --out hits/test50_gold.json
uv run ws3 run --questions data/bioasq/ws3_test50.json --hits hits/test50_gold.json --out results/test50_gold.jsonl
uv run ws3 grade --results results/test50_gold.jsonl --questions data/bioasq/ws3_test50.json
uv run ws3 metrics --results results/test50_gold.jsonl --questions data/bioasq/ws3_test50.json
uv run ws3 report --results results/test50_gold_graded.jsonl --questions data/bioasq/ws3_test50.json
```

More detail (splits, the human audit, experiments) is in [WS3_GUIDE.md](WS3_GUIDE.md).

## Inspecting results

`ws3 report` writes a single HTML file (for example `results/dev_pubmed_report.html`) that opens
in any browser. For every question it shows:

- the question, and the reference answer and gold PMIDs when the questions file has them
- the overview, each sentence labelled **Supported**, **Not supported**, **Contradicted** or
  **No valid citation**
- under each citation, the judge's verdict and its one-line reason
- citations dropped by Check 1 (PMIDs that were not among the given abstracts)
- every abstract the generator was given, marked as cited or not, with a PubMed link
- the raw LLM reply and the run settings

For a quick look in the terminal: `uv run ws3 show --results results/dev_pubmed.jsonl`.

## Use from Python (for WS4)

```python
from publens_ws3 import overview

result = overview(question, hits)   # hits: [{"pmid", "title", "abstract", "year", "score"}, ...]
for s in result["sentences"]:
    print("OK " if s["supported"] else "?? ", s["text"], s["pmids"])
```

Output format: [schemas/overview.schema.json](schemas/overview.schema.json).
Example output: [examples/overview_example.json](examples/overview_example.json).

## Commands

| Command | What it does |
|---|---|
| `llm-ping`, `llm-models` | test the LLM connection / list model ids |
| `prepare-bioasq` | dev / test / WS3-test splits from a BioASQ file |
| `build-hits` | evidence per question: `gold`, `pubmed`, `trec` (WS2 run file), `search` (WS2 function) |
| `run` | generate + verify overviews (resumable, cached) |
| `report` | HTML page with every question, abstract, sentence and verdict |
| `grade` | compare answers with BioASQ expert answers (Claude Opus 5) + official BioASQ metrics |
| `ask`, `show` | answer one question / print results in the terminal |
| `metrics`, `compare` | faithfulness metrics and experiment tables |
| `selfcheck`, `snippet-test` | judge sanity tests (hand-made cases; BioASQ snippets + perturbations) |
| `audit-export`, `audit-score` | blind human audit sheets; kappa, precision, recall |
| `audit-rescore` | score the same audited pairs with another verifier |
| `errors` | error-analysis sheet of unsupported sentences |

Every command accepts `--config FILE` and `--set section.key=value`.

## Configuration presets

| File | Use |
|---|---|
| `configs/default.toml` | all settings, commented (TAMU generator + GPT-5.5 judge) |
| `configs/gemini.toml` | everything on a free Google AI Studio key |
| `configs/offline.toml` | mock LLM + word-overlap checker, no network |
| `configs/offline_judge.toml` | mock LLM + mock judge, tests the judge code path offline |
| `configs/offline_inject.toml` | offline, with planted mistakes the checks must catch |
| `configs/low_thinking.toml` | less hidden reasoning (fewer tokens, fixes empty replies) |
| `configs/ollama.toml` | local open-weight generator through Ollama |
