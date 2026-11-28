# PubLens WS3 Final Report

Karan Sharma · 2026-11-28

## Summary

WS3 works: on 50 BioASQ test questions answered from the experts' own abstracts, 96.0% of generated sentences are supported by their citations, and Claude Opus 5 rates 86% of answers as fully agreeing with the BioASQ expert answer.

- **Faithful to its sources:** 96.0% of sentences supported (95% CI 93.5–98.5%). No invented PMIDs, no uncited sentences, and 84% of answers are supported in every sentence.
- **Correct against experts:** 92% yes/no accuracy (12 of 13). Factoid strict accuracy is 0.53, or 0.76 when wording differences are forgiven. List F1 is 0.50.
- **Main weaknesses:** list answers miss expert items (60% full agreement), and only 61% of citations back their sentence, because the generator over-cites.
- **Not yet proven:** the judge passed a 10-case self-check (10/10, against 6/10 for word overlap) and spot checks, but its accuracy against human annotators is still unmeasured.

Generation used Gemini 3.5 Flash, verification GPT-5.5 and grading Claude Opus 5, all through TAMU AI Chat.

## How WS3 works

WS3 turns a question and its retrieved abstracts into a short cited answer, then checks every sentence twice before returning it. Three model families split the work, so no model checks its own output.

```
Answer pipeline (every question)
  Question + abstracts -> Generator (Gemini 3.5 Flash) -> Check 1: citations
  -> Check 2: LLM judge (GPT-5.5) -> Repair (optional, off) -> Verified answer
Evaluation (BioASQ questions only)
  Expert answer + verified answer -> Grader (Claude Opus 5) -> Metrics
```

Check 1 is plain code and runs on every cited PMID. The judge reads each cited abstract in full, one call per (sentence, citation) pair, and judges a sentence against all its cited abstracts together when no single one supports it. The grader runs only on BioASQ questions, where expert answers exist.

## Metrics

Two questions decide whether WS3 works: is each sentence true to the abstract it cites (faithfulness), and is the whole answer right (correctness against experts). The four metrics marked primary carry the main claim. The rest catch hard failures or explain the primary numbers.

| Metric | What it measures | How it is computed | Role |
| --- | --- | --- | --- |
| Sentence support rate | Share of sentences backed by their citations | Supported if the judge finds at least one cited abstract supports the sentence, or all its cited abstracts together do. Abstentions are excluded. | Primary: faithfulness |
| Citation precision | Share of citations that actually back their sentence | Supported (sentence, cited abstract) pairs ÷ all valid pairs | Primary: citation quality |
| Expert agreement | Whether the whole answer matches the BioASQ expert answer | The grader labels each answer agrees, partially agrees, disagrees or no answer, against the expert's ideal and exact answer | Primary: correctness |
| Yes/no accuracy and macro F1 | Correct yes/no conclusion | Our conclusion equals the expert's. Macro F1 averages F1 over the yes and no classes. | Primary for yes/no (official BioASQ) |
| Factoid strict and lenient accuracy, MRR | Correct entity | Strict: the top candidate matches an expert synonym. Lenient: any of the top 5 does. MRR: mean of 1 ÷ rank of the first correct candidate. | Official BioASQ |
| List precision, recall and F1 | Correct and complete lists | Our items matched to expert items (synonyms allowed), averaged over questions | Official BioASQ |
| ROUGE-2 and ROUGE-SU4 | Word overlap with the expert's ideal answer | Shared bigrams, and skip-bigrams up to 4 words apart. Recall and F1. | Official BioASQ; a weak signal for long answers |
| Uncited, dropped and contradicted rates | Hard failures | Sentences left with no valid citation; cited PMIDs that were not among the given abstracts (Check 1); sentences a cited abstract contradicts | Safety checks; should be near 0 |
| Fully supported answers | Answers a reader can trust end to end | Share of answers with every sentence supported | Secondary |
| Abstention rate | Questions declined because the abstracts do not answer them | Share of questions the generator marked unanswerable | Secondary |
| Relaxed match | Exact answers with wording differences forgiven | Ignores spacing and hyphens; allows whole-word containment covering at least half the words | Diagnostic only, not official |

The judge's own accuracy decides how far the faithfulness numbers can be trusted. It is measured by the self-check score now, and later by the human audit's precision, recall and Cohen's kappa (see Judge validation).

Terms used in this report:

- **BioASQ:** a biomedical question-answering benchmark. Its Task B training set (5,729 questions) gives, per question, the expert-chosen PubMed articles, answer snippets, an ideal answer and, for yes/no, factoid and list questions, an exact answer.
- **Gold evidence:** answering from the expert-chosen abstracts. This removes retrieval errors, so it is an upper bound on real use.
- **Judge:** the LLM that checks each sentence against each abstract it cites (Check 2).
- **Grader:** the LLM that compares the whole answer with the expert answer and extracts our exact answer for the BioASQ metrics. The scoring after extraction is plain code.
- **Official vs relaxed:** official BioASQ scoring requires an exact match with an expert synonym after lowercasing and removing punctuation. Report official numbers, with relaxed ones beside them.

## Experiments

Nine runs took WS3 from an offline prototype to a graded BioASQ evaluation. Each one either produced a result below or exposed a problem that was then fixed.

| Date | Experiment | Data | Models | Result |
| --- | --- | --- | --- | --- |
| 2026-11-28 | Regrade with a third model family, plus official BioASQ metrics | 50 BioASQ test answers | Grader: Claude Opus 5 | 86% agree with experts (GPT-5.5 grader: 76%). The two graders give the same label on 88% of answers (Cohen's kappa 0.62). |
| 2026-11-28 | Fix and rerun the 3 garbled answers | 3 BioASQ test questions | Gemini 3.5 Flash, GPT-5.5 | Sentence support 89.4% → 96.0%; GPT-5.5 agreement 72% → 76% |
| 2026-11-28 | Full BioASQ test run | 50 questions, gold abstracts | Gemini 3.5 Flash, GPT-5.5 judge and grader | First correctness numbers. Exposed 3 answers garbled by token truncation. |
| 2026-11-28 | BioASQ pilot | First 10 test questions | Same | 39 of 39 sentences supported; 10 of 10 answers agree with experts |
| 2026-11-28 | Dev run on live retrieval | 10 hand-written questions, top 8 PubMed hits each | Gemini 3.5 Flash, GPT-5.5 | 42 of 42 sentences supported, but only 39% of citations back their sentence. Manually reviewed: works as expected. |
| 2026-11-28 | Judge self-check | 10 hand-made claim/abstract pairs | GPT-5.5; word-overlap baseline | 10/10 for GPT-5.5, 6/10 for word overlap |
| 2026-11-28 | TAMU connection tests | Single test calls | Gemini 3.5 Flash, GPT-5.5, Claude Opus 5 | Found the `protected.` model ids, that GPT-5.5 accepts only temperature 1, and that TAMU streams replies unless told not to. All handled in code. |
| 2026-11-27 | Free-tier fallback probe | Single test calls | Google AI Studio models | Gemini 3.5 Flash works (about 1 s). Gemma 4 31B works but takes 30–50 s per call. Pro models have no free quota. Saved as a fallback preset. |
| 2026-11-27 | Verifier redesign and offline smoke test | Synthetic questions with planted errors | Mock generator and mock judge | DeBERTa-v3 NLI replaced by an LLM judge. The fake PMID was dropped, the overclaim flagged and the uncited sentence flagged. |

The DeBERTa-v3 NLI verifier was removed entirely, so no encoder baseline remains. The word-overlap scorer is the offline baseline.

## Faithfulness on BioASQ

After the truncation fix, 96.0% of the 202 scored sentences are supported by their citations, and no answer cites a PMID it was not given. The weak spot is citation precision: 39% of citations do not back the sentence they are attached to.

| Metric (50 questions, gold abstracts) | First run | After fix |
| --- | --- | --- |
| Sentence support rate (95% CI) | 89.4% (79.9–97.1) | 96.0% (93.5–98.5) |
| Supported only by combining citations | 7.7% | 10.4% |
| Citation precision (95% CI) | 63.9% (54.9–73.2) | 60.8% (51.8–70.0) |
| Sentences without a valid citation | 7.7% | 0.0% |
| Sentences a cited abstract contradicts | 0.0% | 1.0% (2 sentences) |
| Citations dropped by Check 1 | 0.0% | 0.0% |
| Answers with every sentence supported | 81.6% | 83.7% (41 of 49) |
| Answers that note disagreement between studies | 10.2% | 14.3% |
| Answers garbled by truncation | 3 (6%) | 0 |
| Abstentions | 1 (2.0%) | 1 (2.0%) |
| Median seconds per question | 17.7 | 18.1 |

The fix reran only the 3 garbled answers, so the other 47 are identical in both columns. The 95% intervals come from resampling whole answers, 1,000 times.

- **Citations:** 319 (sentence, abstract) pairs were judged: 194 supported, 122 not supported and 3 contradicted. Sentences carry 1.6 citations on average.
- **Evidence:** every abstract given was a BioASQ gold article. Questions had 1 to 8 abstracts (median 6.5); 12 questions had only one, which makes citing easy.
- **Abstention:** the only one was the question on whether prosopagnosia is inherited or acquired, where the model said the abstracts do not settle heritability.
- **Cost:** generation used 258,795 tokens (median 5,359 per question). Most of it is Gemini's hidden reasoning.

## Correctness against experts

Claude Opus 5 rates 86% of answers as fully agreeing with the BioASQ expert answer, and none as disagreeing. List questions are the clear weak spot.

| Question type | n | Agrees (Claude Opus 5) | Agrees (GPT-5.5) |
| --- | --- | --- | --- |
| Factoid | 17 | 94% | 88% |
| Yes/no | 13 | 92% | 85% |
| Summary | 10 | 90% | 70% |
| List | 10 | 60% | 50% |
| All types | 50 | 86% | 76% |

The two graders gave the same label to 44 of 50 answers (88%, Cohen's kappa 0.62). Every split went the same way: Opus 5 was more lenient, moving 5 answers from "partly agrees" to "agrees" and the DIPG answer from "disagrees" to "partly agrees".

The official BioASQ metrics below are computed by plain code from the exact answers the grader extracted:

| Question type | n | Metric | Official (strict match) | Relaxed match |
| --- | --- | --- | --- | --- |
| Yes/no | 13 | Accuracy | 0.923 |  |
| Yes/no | 13 | Macro F1 | 0.955 |  |
| Factoid | 17 | Strict accuracy | 0.529 | 0.765 |
| Factoid | 17 | Lenient accuracy (top 5) | 0.588 | 0.824 |
| Factoid | 17 | MRR | 0.559 | 0.794 |
| List | 10 | Mean precision | 0.469 | 0.583 |
| List | 10 | Mean recall | 0.568 | 0.661 |
| List | 10 | Mean F1 | 0.505 | 0.607 |
| All | 50 | ROUGE-2 recall / F1 | 0.382 / 0.178 |  |
| All | 50 | ROUGE-SU4 recall / F1 | 0.392 / 0.176 |  |

- **Factoid misses are mostly wording.** Of the 8 strict misses, 4 are correct under relaxed matching and 1 is correct at rank 2. Two more differ only in phrasing ("Statin therapy" vs "Statin treatment"). Only the prosopagnosia answer is a real miss.
- **List scores combine missing items with noisy references.** Some expert exact-answer lists disagree with the same question's ideal answer (fecal transplant example).
- **ROUGE F1 is low by design.** Our answers run 3–5 sentences against short expert answers, so recall (0.38) is the more useful number.

## Dev run on live PubMed retrieval

On 10 hand-written questions answered from a live PubMed keyword search, every one of the 42 sentences was supported, but only 39% of citations backed their sentence (95% CI 26–56%). These questions have no expert answers, so this run tests faithfulness only. The answers were also reviewed by hand and judged correct.

| Question | Sentences | Citations that back their sentence | Sentences needing combined citations |
| --- | --- | --- | --- |
| Can taking metformin lower the risk of colon cancer in people with diabetes? | 4 | 3 of 10 | 3 |
| Do statins reduce the risk of atrial fibrillation after heart surgery? | 4 | 2 of 8 | 2 |
| Is vitamin D supplementation effective at preventing fractures in older adults? | 5 | 2 of 12 | 3 |
| Does aspirin prevent heart attacks in people without heart disease? | 5 | 5 of 8 | 0 |
| Are SGLT2 inhibitors helpful for heart failure patients without diabetes? | 3 | 3 of 3 | 0 |
| Does regular coffee drinking increase the risk of high blood pressure? | 4 | 4 of 8 | 1 |
| Is cognitive behavioral therapy effective for chronic insomnia? | 4 | 2 of 7 | 2 |
| Do probiotics prevent diarrhea caused by antibiotics? | 4 | 3 of 5 | 1 |
| Is exercise helpful for reducing symptoms of depression? | 5 | 5 of 5 | 0 |
| Does long-term proton pump inhibitor use increase kidney disease risk? | 4 | 2 of 13 | 2 |

- **Over-citation is worse than on BioASQ (39% vs 61%):** search results are broader than expert-chosen articles, and the model cites many of them per sentence (1.9 on average).
- **Combined support matters:** 14 of 42 sentences (33%) passed only when their cited abstracts were judged together.
- **The judge is strict in a useful way:** in the aspirin answer it rejected two of three citations for "any reduction in cardiovascular events is accompanied by an increased risk of major bleeding", because those studies covered one population or did not show it held every time.
- **Disagreement is reported:** half the answers note conflicting studies. The proton pump inhibitor answer has 2 sentences a cited abstract contradicts.

## Judge validation

The GPT-5.5 judge passes every check run so far, including all four error types that word overlap misses. Its accuracy against human annotators, the measurement the faithfulness numbers ultimately rest on, has not been run yet.

| Check | What it tests | Result |
| --- | --- | --- |
| Self-check, 10 hand-made pairs | 5 supported claims, plus an overclaim, a wrong number, a reversed direction, a wrong population and an unrelated claim | GPT-5.5: 10/10. Word overlap: 6/10; it accepted the overclaim, wrong number, reversed direction and wrong population. |
| Planted errors, offline | A mock generator cites a fake PMID, writes an overclaim and leaves a sentence uncited | All three caught: fake PMID dropped by Check 1, overclaim judged not supported, uncited sentence flagged |
| Manual review of the dev run | Do the verdicts and reasons match the abstracts? | Judged correct; reasons name the specific mismatch (population, missing outcome, over-general claim) |
| Expert answers, indirectly | Does the judge flag sentences in answers experts would mark wrong? | In the one wrong yes/no answer, it rejected the sentence that overstated benefits |
| Snippet test (BioASQ expert snippets plus altered copies) | Precision and recall on hundreds of pairs | Not run yet |
| Human audit (150 pairs, 2 blind annotators) | Judge precision, recall and Cohen's kappa against people | Not run yet |

Two caveats:

- **Verdicts can vary between runs:** GPT-5.5 on TAMU accepts only temperature 1. All reported verdicts are cached, so the numbers here are fixed, but a fresh rerun could differ slightly.
- **Disagreement sentences get false "contradicted" flags:** a sentence saying studies disagree cites studies on both sides, and the judge marks the opposing ones as contradicting it. One of the two contradicted BioASQ sentences is this case.

## Errors found

The truncation bug and the setup problems are fixed. The remaining errors are generator behaviours that a revised prompt (v2) should target, plus one judge blind spot.

| Error | How often | Example | Status |
| --- | --- | --- | --- |
| Hidden reasoning used up the token limit | 3 of 50 first-run answers | The answer on PANDAS disease came back as the tail of the model's thoughts ("Wait, I had a typo…"): 3,929 of 4,096 tokens went on reasoning | Fixed: limit raised to 16,384; the generator retries when the JSON reply is missing |
| Incomplete list answers | 4 of 10 list answers | Fecal transplants: missed Parkinson's disease, chronic diarrhoea and urinary stone disease. Neuropathic pain in children: missed oxcarbazepine and pregabalin. | Open: prompt v2 should name every item found, with room for longer lists |
| No clear yes/no conclusion | 1 of 13 yes/no answers | DIPG radiotherapy: the expert says no benefit. Ours reported equal survival but also "offers benefits" (shorter, cheaper) and never said no. | Open: prompt v2 should start yes/no answers with Yes or No |
| Over-citation | 39% of BioASQ citations and 61% of dev citations do not back their sentence | Dev aspirin answer: 3 abstracts cited for a bleeding-risk claim that only 1 supports | Open: prompt v2 (cite only supporting abstracts), or a repair pass that drops failed citations |
| Over-cautious answer | 1 question | Prosopagnosia: said the abstracts do not settle heritability; the expert says both inherited and acquired | Open: check whether the given abstract states heritability |
| Missing mechanism in a summary | 1 of 10 summaries | Oncogene addiction: right definition, but left out the "oncogenic shock" mechanism | Open, minor |
| Wording mismatches in official scores | Factoid strict 0.53 vs relaxed 0.76 | "February 2020" vs the expert's "In February 2020"; "LAMP-2A" vs "LAMP2A" | Reported both ways; long term, the generator should output exact answers directly |
| False "contradicted" flags | 1 of 2 contradicted sentences | Autism endoscopy: a sentence saying studies disagree was flagged by the studies on the other side | Open: judge prompt v2 should accept a stated disagreement |
| Setup problems | Found once each | TAMU streamed replies by default; GPT-5.5 rejects temperature 0; model ids need a `protected.` prefix; Gemma's visible reasoning could be misread as its verdict | Fixed in code |

## Worked examples

Three answers show how the checks and the metrics behave: one fully right, one incomplete, and one with the wrong overall conclusion.

### Fully right: the drug behind the code name LY450139 (factoid)

- **Expert:** names semagacestat and its mechanism.
- **Ours (4 sentences):** "LY450139 is the investigational name of the drug semagacestat. Semagacestat is a functional gamma-secretase inhibitor that has been studied as a potential treatment for Alzheimer's disease…"
- **Judge:** all 4 sentences supported. It accepted only 1 of the 6 citations on the first sentence, because the other 5 abstracts name LY450139 as semagacestat without calling it the "investigational name". The judge is very literal.
- **Grade:** agrees; only the chemical name was left out. Factoid strict accuracy 1.

### Incomplete: diseases treated with fecal transplants (list)

- **Expert:** the reference paragraph and the reference item list name different sets of diseases; between them they include Parkinson's disease, chronic diarrhoea and urinary stone disease.
- **Ours (5 sentences):** C. difficile infection, ulcerative colitis, irritable bowel syndrome, hepatic encephalopathy, graft-versus-host disease, metabolic syndrome, obesity and more, all from the given abstracts.
- **Judge:** all 5 sentences supported.
- **Grade:** partially agrees; it misses Parkinson's disease, chronic diarrhoea and urinary stone disease. Official list F1 is 0, even with relaxed matching: "Clostridium" does not match the renamed "Clostridioides", and the expert's two answers list different diseases.

### Wrong conclusion: hypofractionated radiotherapy for DIPG (yes/no)

- **Expert:** no benefit over conventional fractionation.
- **Ours (4 sentences):** similar survival to conventional radiotherapy; "well tolerated and offers benefits by shortening the treatment period, reducing related costs…"; no survival gain with temozolomide; failed non-inferiority in one trial.
- **Judge:** rejected the "offers benefits" sentence (none of its 4 abstracts state all of it) and supported the other 3.
- **Grade:** GPT-5.5 said disagrees, Opus 5 said partially agrees. The extracted yes/no was "unclear", so it scores as wrong. Each sentence can be faithful while the answer as a whole never says no.

## Conclusions

1. **WS3 produces faithful, cited answers.** 96.0% of sentences are supported, and no answer cited a PMID it was not given across 398 citations in the BioASQ and dev runs. Listing the allowed PMIDs in the prompt works, and Check 1 never had to fire.
2. **Answers are mostly correct, except lists.** Expert agreement (Opus 5) is 90–94% for yes/no, factoid and summary questions, but 60% for lists, where answers miss expert items.
3. **Faithful sentences do not guarantee a correct answer.** The DIPG answer had 3 of 4 sentences supported yet never reached the expert's "no". Both checks are needed: the judge for each sentence, the expert comparison for the whole answer.
4. **Citation precision is the main quality gap.** Only 61% of citations back their sentence on BioASQ, and 39% on live PubMed results. Part of this is over-citing, and part is the judge's literal reading (LY450139 example).
5. **An LLM judge is needed; word overlap is not enough.** On the self-check it scored 10/10 against 6/10, catching wrong numbers, reversed directions and wrong populations. Its reasons make every verdict auditable.
6. **The grader moves the headline by 10 points.** GPT-5.5 gives 76% agreement and Opus 5 gives 86%. They agree on 88% of labels (kappa 0.62, substantial), and Opus is the more lenient on every split. Report the grader used, and settle the gap with the human audit.
7. **Official BioASQ exact-match scores understate prose answers.** Factoid strict accuracy is 0.53 but 0.76 with wording forgiven. Some references are internally inconsistent (fecal transplant example). Report official scores, with relaxed scores and the grader beside them.
8. **Long-reasoning models need large token limits.** At 4,096 tokens, 6% of answers were silently garbled. Every LLM reply is cached, so fixes and regrades cost nothing to rerun.

## Limitations

The numbers are a best case on a small sample, checked by LLMs whose own accuracy is not yet measured against people.

- **Perfect retrieval:** the BioASQ run used the experts' own abstracts. Real use depends on WS2's retrieval; on live PubMed results, citation precision fell to 39%.
- **Small sample:** 50 questions, with only 10 list and 13 yes/no questions. The citation-precision interval is ±9 points.
- **The judge is unvalidated against humans:** without the audit, the 96.0% support rate is the judge's estimate, not a measured truth.
- **The grader is an LLM too:** it also extracts our exact answers for the BioASQ metrics. Swapping graders changed agreement by 10 points.
- **Possible memorisation:** BioASQ questions are public, so the generator may know some answers from training. The judge keeps citations honest, but correctness may be inflated.
- **Run-to-run variation:** GPT-5.5 runs at temperature 1, so uncached reruns may differ slightly.
- **Mixed token limits:** 47 answers were generated at 4,096 tokens and 3 at 16,384. A clean final number needs a fresh rerun of all 50.
- **Easy cases included:** 12 of the 50 questions had only one abstract, which makes the citation task trivial.
- **One reviewer for the dev run:** its manual check was done by one person, and its questions have no expert answers.

## Next steps

The human audit comes first, because every faithfulness number depends on the judge. The prompt changes come next, because they target the three largest error types.

- [ ] Run the human audit: 150 (sentence, abstract) pairs, 2 annotators who did not build the system, blind to the judge's verdicts. Report the judge's precision, recall and Cohen's kappa (`ws3 audit-export`, `ws3 audit-score`).
- [ ] Run the snippet test on the 50 dev questions: BioASQ expert snippets as known-supported pairs, plus altered copies as known-unsupported ones (`ws3 snippet-test --perturb`).
- [ ] Generator prompt v2: start yes/no answers with Yes or No, name every list item found, cite only abstracts that support the sentence, and output the exact answer as its own field. Rerun the same 50 questions and compare with v1.
- [ ] Judge prompt v2: accept a sentence that states a disagreement when its citations show both sides.
- [ ] Rerun all 50 at the 16,384-token limit for one uniform final number.
- [ ] Answer the same 50 questions from WS2's retrieval results, to measure the cost of real retrieval.
- [ ] Try the repair pass (`repair.mode=drop` and `regenerate`) and report first-pass vs repaired support.
- [ ] Scale to the 350-question test split once the prompts are final.

## Reproduce

Every number in this report comes from the [publens-ws3 repository](https://github.com/KaranSharma18/publens-ws3) with the settings below. All model calls go through TAMU AI Chat and are cached, so reruns reproduce the same replies.

| Component | Model (TAMU id) | Settings |
| --- | --- | --- |
| Generator | `protected.gemini-3.5-flash` | Temperature 0. Top 8 abstracts, each up to 2,500 characters. 3–6 sentences, JSON output, prompt v1. Token limit 16,384 (4,096 for 47 of the 50 BioASQ answers). |
| Judge (Check 2) | `protected.gpt-5.5` | Temperature 1 (the only value accepted). Whole title and abstract per citation, combined check on, prompt j1, 4 parallel calls. |
| Grader | `protected.Claude-Opus-5` | Temperature 0, token limit 4,096, prompt g2 |
| Data | BioASQ Task B `training14b.json` | 5,729 questions, split with seed 42 into dev (50) and test (350). The WS3 test set is the first 50 test questions: 17 factoid, 13 yes/no, 10 list and 10 summary. |

```
uv run ws3 selfcheck
uv run ws3 prepare-bioasq --bioasq data/bioasq/raw/training14b.json --out data/bioasq
uv run ws3 build-hits --questions data/bioasq/ws3_test50.json --source gold --out hits/test50_gold.json
uv run ws3 run --questions data/bioasq/ws3_test50.json --hits hits/test50_gold.json --out results/test50_gold.jsonl
uv run ws3 metrics --results results/test50_gold.jsonl --questions data/bioasq/ws3_test50.json
uv run ws3 grade --results results/test50_gold.jsonl --questions data/bioasq/ws3_test50.json
uv run ws3 report --results results/test50_gold_graded.jsonl --questions data/bioasq/ws3_test50.json

uv run ws3 build-hits --questions data/dev_questions.json --source pubmed --out hits/dev_pubmed.json
uv run ws3 run --questions data/dev_questions.json --hits hits/dev_pubmed.json --out results/dev_pubmed.jsonl
```

The full answers, every abstract given and every judge reason are in the HTML reports `results/test50_gold_graded_report.html` and `results/dev_pubmed_report.html`. BioASQ data and results are kept out of the public repository, because BioASQ's terms do not allow redistribution. Token use for the BioASQ run: 258,795 for generation and 59,769 for grading. The judge used about 375,000 tokens across all runs.

## Per-question results

The table of all 50 BioASQ test questions, with each answer's support, citations, grades and exact-answer score, is left out of this public copy: it quotes the BioASQ questions word for word, and BioASQ data may not be redistributed. It is in the team's copy of this report and in `results/test50_gold_graded_report.html`, which anyone with BioASQ access can regenerate with the commands under Reproduce.
