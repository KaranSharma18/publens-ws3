# PubLens WS3 Guide: Cited AI Overview + Verification

This file explains WS3 from the ground up: what it does, how the code is organized, how to run
it, how to test it, what to record, which experiments to run and how to write it up.

---

## 0. The short version

WS2 finds papers. **WS3 writes a short answer from those papers, and checks every sentence
against the paper it cites.**

```
question + top-8 abstracts (from WS2)
        |
        v
  [1] pick evidence        top 8 abstracts, labeled by PMID
  [2] LLM writes overview  3-6 sentences, each citing [PMID]s, JSON output
  [3] parse                sentences + cited PMIDs
  [4] Check 1              is each cited PMID one of the 8 given?   (drop if not)
  [5] Check 2 (LLM judge)  does the cited abstract support the sentence?
  [6] (optional) repair    drop or rewrite unsupported sentences
        |
        v
JSON for WS4's UI: sentences + citations + supported yes/no + scores
```

Commands, in the order you will use them:

```
uv sync --extra dev                                  # install (once)
uv run pytest                                        # 72 tests, all offline
uv run ws3 llm-ping                                  # does the TAMU API answer?
uv run ws3 selfcheck                                 # does the LLM judge work?
uv run ws3 prepare-bioasq --bioasq training14b.json  # dev / test splits
uv run ws3 build-hits ...                            # evidence for each question
uv run ws3 run ...                                   # generate + verify overviews
uv run ws3 report ...                                # HTML page to inspect every answer
uv run ws3 metrics ...                               # Table 4 numbers
uv run ws3 audit-export ...  /  audit-score ...      # the human audit
```

---

## 1. Assumptions and decisions (my best guesses; easy to change)

| Decision | What the code does | How to change it |
|---|---|---|
| LLM | Gemini Flash through **TAMU AI Chat's OpenAI-compatible API**, temperature 0 | `configs/default.toml` `[llm]`, or `.env` |
| API address | `https://chat-api.tamu.ai/openai` (the address community tools use). **Confirm it in the API documentation at docs.tamus.ai.** If the AI Chat key is refused for API calls, TAMU also lists a "TAMU AI Gateway" among its developer AI tools. | `LLM_BASE_URL` in `.env` |
| Model id | `gemini-3.5-flash` (a guess at the exact id) | Run `uv run ws3 llm-models`, then set `LLM_MODEL` |
| Output format | LLM returns **JSON** (`sentences[{text, pmids}]`); falls back to plain text with `[PMID n]` tags | `generation.output_format=text` |
| Evidence size | top **8** abstracts, each capped at 2,500 characters | `generation.top_k`, `generation.max_abstract_chars` |
| Verifier | **LLM judge**: `gpt-5.5` through TAMU AI Chat reads each cited abstract and returns supported / contradicted / not_supported (scored 1 / 0). A different model family from the generator. | `[judge]` section, `JUDGE_MODEL` in `.env` |
| Premise | the judge reads the whole title + abstract, one call per (sentence, citation) | - |
| Supported | the judge's verdict is `supported`. "Partly backed" or "not stated" counts as **not** supported. | the judge prompt in `verify/judge.py` |
| Multi-citation | if no single cited abstract supports a sentence, judge the cited abstracts **together** | `verifier.combine_citations=false` |
| Abstention | if the abstracts don't answer, the LLM says so; scored separately, not as a failure | prompt rule 7 |
| Data | BioASQ Task B training 14b; seed 42; dev = 50, test = 350, **WS3 test = first 50 of test** | `prepare-bioasq --split-file` uses WS1's split instead |
| Evidence source | start with **gold** abstracts (perfect retrieval), switch to WS2's results when ready | `build-hits --source gold / trec / search / pubmed` |
| Audit | 150 pairs, 75 judged supported + 75 not, 50 double-labeled; partial = not supported (strict) | `audit-export --n --overlap` |

**TAMU tokens:** TAMU AI Chat gives campus members a limited number of free tokens each day,
renewed between 6 and 7 p.m. So every LLM reply is cached on disk (`cache/llm/`). Rerunning a
command costs nothing, and the demo never waits on the network. One 50-question run is roughly
200K tokens (about 3-4K per prompt), more if the model "thinks".

---

## 2. Setup on Windows with uv

1. **Unzip** the project and open a terminal in the folder.
2. **Install:**
   ```
   uv sync --extra dev
   ```
   This installs `requests` and pytest. There is no local model: both the generator and the
   judge are called through the TAMU API.
3. **Keys:** copy `.env.example` to `.env` and fill in:
   ```
   LLM_API_KEY=sk-...        # TAMU AI Chat API key
   JUDGE_MODEL=gpt-5.5       # only if `ws3 llm-models` names GPT-5.5 differently
   NCBI_API_KEY=...          # optional, free; raises PubMed's limit from 3 to 10 requests/s
   ```
   `.env` is read automatically and is git-ignored.
4. **Check everything:**
   ```
   uv run pytest
   uv run ws3 llm-models
   uv run ws3 llm-ping
   uv run ws3 selfcheck
   ```
   `selfcheck` sends 10 small judge calls.

**Offline smoke test (no key, no internet):**
```
uv run ws3 build-hits --questions data/sample/bioasq_sample.json --source gold --abstracts data/sample/abstracts.json --out hits/sample_gold.json
uv run ws3 run --config configs/offline_inject.toml --questions data/sample/bioasq_sample.json --hits hits/sample_gold.json --out results/smoke.jsonl --fresh
uv run ws3 show --results results/smoke.jsonl
uv run ws3 report --results results/smoke.jsonl --questions data/sample/bioasq_sample.json
```
`configs/offline_judge.toml` runs the same with a mock judge. The mock LLM deliberately cites a fake PMID and writes an overclaim. The output shows Check 1
dropping the fake PMID and Check 2 flagging the overclaim. The sample data is **synthetic**
(invented abstracts, fake PMIDs 99xxxxxx), only for testing.

---

## 3. Project layout

```
publens-ws3/
  configs/
    default.toml          all settings, commented
    offline.toml          mock LLM + word-overlap scorer (no key, no network)
    offline_judge.toml    mock LLM + mock judge (tests the judge code path offline)
    offline_inject.toml   same, with planted mistakes to watch the checks work
    low_thinking.toml     less hidden "thinking" (saves tokens; fixes empty replies)
    ollama.toml           local open-weight LLM (qwen3:8b)
    gemini_direct.toml    Google's own endpoint (only if not using TAMU)
  src/publens_ws3/
    overview.py           overview(question, hits) -> dict   <- what WS4 imports
    generate.py           pick evidence, call LLM, retry if unparseable
    prompts.py            the prompt (rules), repair prompt, perturbation prompt
    parse.py              JSON / text reply -> sentences + PMIDs
    schemas.py            Hit, SentenceResult, OverviewResult (the contracts)
    text_utils.py         sentence splitter, citation regexes, keywords
    config.py             TOML + .env + --set overrides
    cli.py                the `ws3` command
    report.py             HTML run report (`ws3 report`)
    llm/
      openai_compat.py    TAMU / Gemini / Ollama / vLLM client (retries, errors)
      cache.py            disk cache of LLM replies
      mock.py             offline fake LLM for tests and demos
    verify/
      citation_check.py   Check 1
      judge.py            the LLM judge: prompt, verdict parsing, parallel calls
      scorers.py          word-overlap baseline + build_scorer()
      windows.py          premise windows (word-overlap baseline only)
      verifier.py         Check 2 + combined check + relabel()
    data/
      bioasq.py           load / normalize / split BioASQ
      pubmed.py           E-utilities ESearch + EFetch with cache; offline JSON store
      hits.py             evidence providers: gold, pubmed, trec, search, file
    eval/
      metrics.py          faithfulness metrics + bootstrap CIs + compare table
      audit.py            blind audit sheets, kappa, precision/recall, corrected rate
      snippet_test.py     verifier test from BioASQ snippets (+ LLM perturbations)
      selfcheck.py        10 hand-made verifier cases
      errors.py           error-analysis sheet
      threshold.py        threshold sweeps
      stats.py            kappa, ROC AUC, bootstrap
  data/
    sample/               SYNTHETIC BioASQ-format questions + abstracts (tests, smoke runs)
    dev_questions.json    10 hand-written questions with keyword forms
  schemas/overview.schema.json   the output format for WS4
  examples/overview_example.json an example output (mock LLM, synthetic data)
  tests/                  72 tests (pytest), all offline
```

---

## 4. How the pipeline works, step by step

### Step 1: pick the evidence (`generate.select_hits`)
Takes the first 8 unique hits that have text, in WS2's order. The prompt shows each as
`[PMID 12345678] (2019) Title` followed by the abstract (capped at 2,500 characters).

### Step 2: the prompt (`prompts.py`)
The rules the LLM gets:
1. 3-6 sentences that answer the question.
2. Only the abstracts below, no outside knowledge.
3. Every sentence cites at least one supporting abstract.
4. Only cite listed PMIDs; never invent one.
5. Keep populations, outcomes, numbers and hedging exactly as reported.
6. If abstracts disagree, say so and cite both sides.
7. If they don't answer the question, say so in one sentence (no citation).

It asks for JSON: `{"answerable", "notes_disagreement", "sentences": [{"text", "pmids"}]}`.
The allowed PMIDs are listed explicitly, which cuts invented citations. Rule 5 targets the most
common failure: overclaiming ("associated with" becoming "causes", one population becoming
"everyone").

### Step 3: parse (`parse.py`)
Finds the JSON even inside ```json fences or with trailing commas. It also collects any
`[PMID n]` tags written inside the text. If the reply has no JSON at all, it falls back to
sentence splitting + citation regexes. If the reply is broken (e.g. cut off), it asks the LLM
once more (`generation.parse_retries`).

### Step 4: Check 1, the citation check (`verify/citation_check.py`)
Each cited PMID must be one of the 8 given. Others are **dropped** and recorded in
`dropped_pmids`. A sentence left with no valid citation is **uncited** (counts as unsupported).

### Step 5: Check 2, the LLM judge (`verify/judge.py`, `verify/verifier.py`)
For each (sentence, cited abstract) pair, a second LLM (`[judge]`, default `gpt-5.5` through
TAMU) gets the title + abstract and the sentence, and answers in JSON:
`{"verdict": "supported" | "contradicted" | "not_supported", "reason": "..."}`.
- **supported**: every factual part (population, intervention, outcome, direction and size of
  the effect, numbers, certainty) is stated in the abstract or follows directly from it.
- **contradicted**: the abstract says the opposite or gives a conflicting number.
- **not_supported**: anything else, including partly backed claims and overstated certainty.

The verdict becomes a score (supported = 1, else 0; contradicted also sets the contradiction
score to 1) and the label `entailed` / `contradicted` / `not_entailed`. The judge's reason is
stored in `details[pmid].reason`.

Why a different model family from the generator: a model checking its own output tends to
share its mistakes. Why "not stated" counts as unsupported: that is exactly what an overclaim
looks like. Judge calls run in parallel (`judge.max_workers`) and are cached in `cache/judge/`.

A sentence is **supported** if at least one citation is judged supported (`support_mode = single`).

### Step 5b: the combined check
Some sentences synthesize two studies ("A reduced X [1], and B confirmed it in older adults
[2]"). If no single citation entails the sentence and it cites 2+ abstracts, the verifier joins
all cited abstracts and asks the judge again (`support_mode = combined`, reason in
`combined_reason`).

### Step 6 (optional): repair (`repair.mode`)
- `drop`: delete unsupported sentences.
- `regenerate`: send the LLM its answer with the unsupported sentences flagged, ask it to fix
  or delete them, then verify again.

The first pass is kept in `meta.repair` so you can report before/after. It's off by default,
because the main result should show the raw model's faithfulness. Repair is an experiment (E5).

### Output: the WS4 contract (`schemas/overview.schema.json`)
```json
{
  "question": "...",
  "answerable": true,
  "sentences": [
    {"text": "In adults with type 2 diabetes, metformin use was associated with ...",
     "pmids": ["99100001"], "verdicts": {"99100001": 1.0}, "supported": true,
     "support_mode": "single", "contradicted": false,
     "details": {"99100001": {"entailment": 1.0, "contradiction": 0.0, "label": "entailed",
                              "best_window": "...", "reason": "The cohort reports ..."}}}
  ],
  "dropped_pmids": ["99999999"],
  "evidence": [{"pmid": "...", "title": "...", "abstract": "...", "year": 2019}],
  "meta": {"config": {...}, "parse_mode": "json", "usage": {...}, "timings": {...}}
}
```
WS4 needs only `text`, `pmids`, `supported` (green check vs warning), `contradicted` (red flag),
and `evidence` to show abstracts. `details[pmid].reason` makes a nice hover tooltip.

In Python:
```python
from publens_ws3 import overview
result = overview(question, hits)   # hits = list of {"pmid","title","abstract","year","score"}
```
Models load once and are reused across calls.

---

## 5. Runbook: what to run, in order

### Step A: connect and sanity-check (30 minutes)
```
uv run ws3 llm-models          # copy the exact Gemini Flash id (LLM_MODEL) and GPT-5.5 id (JUDGE_MODEL) into .env
uv run ws3 llm-ping
uv run ws3 selfcheck           # expect >= 9/10 with the LLM judge
```

### Step B: data (15 minutes)
```
uv run ws3 prepare-bioasq --bioasq path/to/training14b.json
```
This writes `data/bioasq/dev.json` (50), `test.json` (350), `ws3_test50.json` (50) and
`split_manifest.json`. If WS1 already made a split, use it so everyone shares the same test
questions:
```
uv run ws3 prepare-bioasq --bioasq path/to/training14b.json --split-file path/to/ws1_split.json
```
Field names follow BioASQ's usual format. Open `dev.json` once to check that questions, gold
PMIDs and snippets came through.

### Step C: develop on dev questions (half a day)
```
uv run ws3 build-hits --questions data/bioasq/dev.json --source gold --out hits/dev_gold.json
uv run ws3 run --questions data/bioasq/dev.json --hits hits/dev_gold.json --out results/dev_gold_v1.jsonl --limit 10
uv run ws3 show --results results/dev_gold_v1.jsonl --index 0
```
Read 10 overviews yourself. Look for wrong citation formats, overclaims, missing
disagreement, and sentences the verifier gets wrong. Change the prompt or settings, bump
`prompt_version` in the config, rerun. Never tune on test questions.

### Step D: choose the threshold on dev (1 hour)
```
uv run ws3 snippet-test --questions data/bioasq/dev.json --n 100 --perturb --out results/snippet_dev
```
This builds verbatim, paraphrased, other-question and perturbed (reversed or changed-number)
pairs from BioASQ snippets and reports accuracy per type, ROC AUC and the best-F1 threshold.
Set `verifier.threshold` to the chosen value in `configs/default.toml` and write it down.

### Step E: the main test run (1-2 hours, mostly waiting)
```
uv run ws3 build-hits --questions data/bioasq/ws3_test50.json --source gold --out hits/test50_gold.json
uv run ws3 run --questions data/bioasq/ws3_test50.json --hits hits/test50_gold.json --out results/test50_gold.jsonl
uv run ws3 metrics --results results/test50_gold.jsonl --questions data/bioasq/ws3_test50.json --out results/test50_gold_metrics
uv run ws3 sweep --results results/test50_gold.jsonl
uv run ws3 errors --results results/test50_gold.jsonl --out results/test50_errors.csv
```
`run` is resumable: if it stops (rate limit, laptop sleep), run the same command again.

### Step F: the human audit (export 5 minutes; labeling ~2 hours per person)
```
uv run ws3 audit-export --results results/test50_gold.jsonl --out audit
```
Send `annotator_A.csv`, `annotator_B.csv` and `AUDIT_GUIDELINES.md` to the two annotators
(WS4 + one of WS1/WS2, **not** you, since you built the verifier). Keep `audit_key.csv`
private until they're done. When the filled sheets come back:
```
uv run ws3 audit-score --audit-dir audit
```

### Step G: plug in WS2's retrieval
With a TREC run file from WS2 plus WS1's corpus:
```
uv run ws3 build-hits --questions data/bioasq/ws3_test50.json --source trec --run path/to/run.trec --corpus path/to/corpus.jsonl --out hits/test50_ws2.json
```
or calling WS2's `search()` directly:
```
uv run ws3 build-hits --questions data/bioasq/ws3_test50.json --source search --search-fn retrieval.search:search --out hits/test50_ws2.json
```
Then run and compute metrics as in Step E with `hits/test50_ws2.json`. Report this as the main
"real pipeline" number, and the gold-hits run as the "perfect retrieval" upper bound.

### Step H: the demo
Run the demo questions once with `ws3 run` or `ws3 ask` before presenting. Replies are cached,
so the live demo repeats them instantly. Rehearse with the network off.

---

## 6. How to test WS3 (and how to show it works)

Testing happens on four levels. Each answers a different question.

**1. Does the code work? Unit and integration tests**
```
uv run pytest
```
72 offline tests cover: sentence splitting and citation parsing (abbreviations, decimals,
trailing citations, bullets); JSON parsing with fences, trailing commas, truncation and
fallbacks; config layering and `.env`; Check 1; Check 2 labels; combined check; relabeling;
the full pipeline with a mock LLM (planted fake PMIDs, overclaims and uncited sentences must be
caught); parse retries and failures; both repair modes; the LLM client against a fake local
server (auth header, 429 retries, content parts, error messages, model listing, caching); the
LLM judge (verdict parsing, failed calls, whole-abstract premises, combined check, the HTML
report); BioASQ loading, splitting and WS1 split files; PubMed
XML parsing; TREC run + corpus hits; metrics; kappa, AUC and bootstrap; the audit round trip
(the sheets must be blind); the snippet test; the CLI workflow end to end.
Run them after every change.

**2. Does the verifier judge correctly? Three tests, increasing in strength**
- `ws3 selfcheck`: 10 hand-made pairs: 5 supported, plus an overclaim, a wrong number, a
  reversed direction, a wrong population and an unrelated claim. The word-overlap baseline gets
  6/10 (it can't see numbers or direction), which is a good line for the report on why a real
  verifier is needed. The LLM judge should get >= 9/10.
- `ws3 snippet-test --perturb` on dev: hundreds of automatic pairs. Verbatim positives must
  be ~100%; perturbed negatives are the hard part. Also gives you the threshold.
- The human audit: the real measurement. Verifier precision and recall against people, plus
  Cohen's kappa between annotators.

**3. Does the whole system behave? Planted errors**
`--config configs/offline_inject.toml` makes the mock LLM cite a fake PMID, write an overclaim
and leave a sentence uncited. All three must be flagged. You can show this in the presentation
as "the checks catch the failures we planted".

**4. Do people agree? Manual review**
Read at least 10 overviews end to end and keep notes. Check whether each answers the question,
whether disagreement is mentioned when the abstracts disagree, and whether citations go to the
right abstract.

---

## 7. What to capture (so every number is reproducible)

Each line of a results file already stores:
- the config fingerprint (LLM, prompt version, top_k, scorer, judge model, threshold,
  repair),
- the evidence shown to the LLM (PMIDs, titles, abstracts),
- the raw LLM reply, the parse mode and the number of LLM calls,
- per sentence: raw and valid PMIDs, dropped PMIDs, the judge's verdict and reason per citation,
  support mode,
- token usage, timings (LLM, verification, total) and whether the reply came from the cache.

Keep these files and name runs so they explain themselves:
```
results/<split>_<evidence>_<variant>.jsonl      e.g. test50_gold_v1.jsonl, test50_ws2_repair.jsonl
hits/<split>_<evidence>.json                    the exact evidence each run used
results/*_metrics.json / .md                    the numbers that go into tables
audit/                                          sheets, key, population, report
data/bioasq/split_manifest.json                 which questions were dev/test, and the seed
cache/pubmed/esearch/*.json                     PubMed responses with timestamps
```
Rules of thumb:
- Change one thing at a time and give the run a new name.
- Bump `generation.prompt_version` whenever the prompt changes.
- Never overwrite a results file you've reported. `--fresh` is only for scratch runs.
- Write the threshold and the date next to every table.

---

## 8. Metrics: definitions and what they tell you

Counted over the non-abstention sentences of answerable overviews:

| Metric | Formula | Tells you |
|---|---|---|
| **Sentence support rate** | supported sentences / sentences | Headline faithfulness. Close to ALCE's "citation recall" (Gao et al., 2023). |
| **Citation precision** | entailed (sentence, citation) pairs / all valid pairs | Are citations pointing at abstracts that actually back the claim? |
| Combined-only support | sentences supported only via the combined check | How often answers synthesize across studies |
| Uncited sentence rate | sentences with no valid citation / sentences | Rule-following |
| Contradicted rate | sentences contradicted by a cited abstract / sentences | The worst errors |
| **Dropped citation rate** | citations failing Check 1 / all citations | Invented or out-of-context PMIDs |
| Fully supported overviews | overviews with all sentences supported / overviews | User-level view |
| Abstention rate | overviews saying "abstracts don't answer" / all | Too high = overcautious; compare with BioASQ, where answers exist |
| Disagreement noted | overviews flagging disagreement / answerable | Proposal feature; check by hand on mixed-evidence questions |
| Gold citation rate | valid citations to BioASQ gold articles / valid citations | Evidence relevance (with WS2 hits) |
| Latency, tokens, cache rate | medians and totals | Cost and demo readiness |

The support rate and citation precision come with **95% bootstrap confidence intervals**,
resampling whole overviews (sentences in one overview are correlated).

**From the audit:**
- **Cohen's kappa** between annotators. Common reading (Landis & Koch): 0.41-0.60 moderate,
  0.61-0.80 substantial, above 0.80 almost perfect.
- **Verifier precision**: when it says supported, how often people agree. **Recall**: of what
  people call supported, how much it finds. Both strict (partial = not) and lenient.
- **Corrected supported share.** The audit oversamples "not supported" pairs, so a plain
  average is biased. The estimate reweights by the verdict mix of the whole run:

  `P(truly supported) = pi * P(S | verifier S) + (1 - pi) * P(S | verifier not S)`

  where pi is the share of pairs the verifier called supported in the full run. This is the
  honest "how faithful are the overviews really" number.

Do **not** pick the threshold on the audit. The audit is test data; the threshold comes from
dev (Step D). `audit-score` still prints a threshold sweep, which is fine to report as
sensitivity analysis.

---

## 9. Experiments (in priority order)

Each changes one thing. Run on `ws3_test50` with the same evidence file unless noted. Compare
with `ws3 compare`:
```
uv run ws3 compare --results results/test50_gold_v1.jsonl results/test50_gold_topk5.jsonl --names baseline topk5 --questions data/bioasq/ws3_test50.json
```

| # | Experiment | Question | How | Cost |
|---|---|---|---|---|
| E1 | **Verifier bake-off** | Which verifier agrees best with humans? | Re-score the same human-labeled pairs with each verifier: `ws3 audit-rescore --audit-dir audit --results results/test50_gold.jsonl --set verifier.scorer=lexical`, then the default judge, then other judge models (`--set judge.model=<id>`). Add `snippet-test` per verifier. | Judge calls only |
| E2 | **Judge sensitivity** | Do conclusions depend on the judge? | Re-run with a second judge model (`--set judge.model=<id>`) and compare support rates. (`ws3 sweep` no longer applies: judge scores are 0 or 1.) | Judge calls only |
| E3 | **Retrieval effect** | How much do WS2's results lose vs perfect retrieval? | Same questions with `hits/..._gold.json` vs `hits/..._ws2.json` (and `--source pubmed`) | 1 run each |
| E4 | **Evidence size** | Does more context help or hurt? | `--set generation.top_k=3`, `5`, `8`, `12` | 1 run each |
| E5 | **Repair pass** | How much does a self-correction pass add? | `--set repair.mode=drop` and `regenerate` (first-pass numbers are in `meta.repair`) | 1 run (regenerate) |
| E6 | **Judge prompt ablation** | Does the strict rubric matter? | Edit `JUDGE_TEMPLATE` in `verify/judge.py`, bump `JUDGE_PROMPT_VERSION`, re-run. Generator replies come from the cache | Judge calls only |
| E7 | **Combined check** | How often do answers need two studies? | `--set verifier.combine_citations=false` | Judge calls only |
| E8 | **Open-weight LLM** | Does the proposal's "open" claim hold? | `--config configs/ollama.toml` on 20 questions | Local compute |
| E9 | **Prompt ablation** | Does rule 5 (keep hedging and numbers) reduce overclaims? | Temporarily delete rule 5 in `prompts.py`, set `--set generation.prompt_version=v1-no-rule5`, run, then restore | 1 run |
| E10 | **Output format** | JSON vs inline tags | `--set generation.output_format=text` | 1 run |
| E11 | **By question type** | Are summary questions harder than yes/no? | `ws3 metrics --results ... --questions data/bioasq/ws3_test50.json --by-type` | None |

Tip: for E6/E7, generator replies are cached, so only the judge reruns.

If time is short, do E1, E2, E3 and E5. They give you a verifier table, a robustness line, the
"perfect vs real retrieval" comparison and an improvement story.

---

## 10. Writing WS3 into the report

**Method (one paragraph each):** generation (model, prompt rules, top_k, JSON); Check 1;
Check 2 (judge model and family, the rubric, "not stated" = unsupported, combined check); the audit design (150 stratified pairs, 2 blind annotators who didn't build the
verifier, 50 overlap, kappa).

**Table 4: faithfulness (50 BioASQ test questions).** Columns: gold evidence | WS2 evidence.
Rows: sentence support rate (95% CI), citation precision, dropped citation rate, uncited rate,
contradicted rate, fully supported overviews, abstention rate. `ws3 metrics` prints these rows.

**Table 5: verifier audit.** Kappa; verifier precision, recall and F1 (strict and lenient);
corrected supported share vs the verifier's own estimate. Add E1 rows (lexical, judge A,
judge B) for the bake-off.

**Error analysis.** Fill the `category` column of `ws3 errors` for ~20 unsupported sentences:
overclaim, wrong detail (number, population, outcome), wrong citation, synthesis, outside
knowledge, verifier miss, uncited. Report counts plus 2-3 real examples next to the cited
passage.

**Figure.** A UI screenshot of one overview with checks and flags, or one verified overview
printed with `ws3 show`.

**Limitations to state honestly:**
- The judge is itself an LLM and can be wrong or inconsistent. The human audit measures how
  often.
- Gold-evidence results are an upper bound.
- The cutoff-year proxy and BioASQ's incomplete gold lists affect the retrieval side.
- Neither Gemini nor GPT-5.5 is open-weight. Say whether E8 was run.
- 50 questions gives wide-ish intervals. The CIs show this.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `HTTP 401/403` | Wrong or missing `LLM_API_KEY` in `.env` |
| `HTTP 404` | Wrong `LLM_BASE_URL` or model id; run `ws3 llm-models` |
| `HTTP 400` with json_mode on | The gateway doesn't support `response_format`; keep `json_mode = false` |
| "Empty reply" or very slow replies | The model spent its token budget on hidden "thinking". Raise `llm.max_tokens`, or lower the thinking with `--config configs/low_thinking.toml` (sets `reasoning_effort = "low"`). Models accept different values (some Gemini 3 models reject `"minimal"`), and `ws3 llm-ping` prints the error if a value is rejected. |
| 429 / rate limits | Retried automatically. The TAMU allowance resets daily (6-7 p.m.); runs resume where they stopped. |
| Judge: `HTTP 400` mentioning temperature | GPT-5-family models may only accept the default; set `temperature = 1.0` under `[judge]` |
| Judge: `HTTP 404` / unknown model | Run `ws3 llm-models` and set `JUDGE_MODEL` in `.env` |
| Judge: 429s | Lower `judge.max_workers` (default 4) |
| CSV shows odd characters in Excel | Files are UTF-8 with BOM; open with Excel's Data > From Text if needed |
| PubMed errors | Add `NCBI_API_KEY`; heavy jobs go best on weekends or after 9 p.m. Eastern (NCBI's advice) |
| Start a run over | `--fresh` (scratch runs only); delete `cache/llm` to force new LLM replies |
| Quoting `--set` JSON in PowerShell | Put the setting in a small TOML file and pass `--config` instead |

---

## 12. FAQ

**Why check each citation separately and also combined?** Most sentences rest on one study,
and single-citation checks are precise. The combined check rescues legitimate synthesis
without letting a sentence borrow support from unrelated citations.

**Why gold abstracts first?** They let WS3 progress without waiting for WS2, and they give an
upper bound. The gap to WS2's results (E3) is itself a finding.

**Why stratified audit sampling?** If 90% of pairs are "supported", a random sample barely
tests the verifier's negatives. Stratifying gives enough of both classes. The reweighting
formula then corrects the overall estimate.

**Why is the person who built the verifier not an annotator?** Knowing what the verifier tends
to say biases the labels. The professor asked for an independent audit.

**Can WS4 show scores?** Yes: `verdicts` has the judge's score per PMID (1 or 0). Show a
check, a warning, or a red flag (`contradicted`), and `details[pmid].reason` on hover.

---

## 13. References

- MiniCheck: Tang, Laban and Durrett, EMNLP 2024. https://github.com/Liyan06/MiniCheck
- SummaC (sentence-level NLI for consistency): Laban et al., TACL 2022.
- ALCE (citation recall/precision for LLM answers): Gao et al., EMNLP 2023.
- BioASQ datasets: https://participants-area.bioasq.org/datasets
- NCBI E-utilities: https://www.ncbi.nlm.nih.gov/books/NBK25499/ and https://www.ncbi.nlm.nih.gov/books/NBK25497/
- TAMU AI Chat (OpenAI-compatible API, daily token allowance): https://www.it.tamu.edu/services/services-by-category/communication-and-collaboration/tamu-ai-chat.html
- Gemini OpenAI compatibility: https://ai.google.dev/gemini-api/docs/openai
