# Experiment 13: source-dependent sentence verifier (started 24 Dec 2026 on the Mac)

The first design that transfers from injected errors to real LLM errors. A verifier reads one summary sentence with its
retrieved evidence and is trained so that the label depends only on the evidence.

**Status:** first result on one seed; seeds and folds running. Not yet run on the server.

**Server update (24 Dec, 19:58):** 42 runs finished on the GPU server (four_row, two_row, clean_cj with 3 seeds; the
ablations and family runs with 1-2 seeds; real_pairs 15 folds; real_sent and real_both partly; NLI baselines; retrieval
test; Qwen3-8B step 0 and speed). Results, configuration and conclusions so far are in
`gpu_server/results/server_24dec/RESULTS.md`. Short version: four_row beats every two-row variant on the held-out
two-sources test (0.89-0.92 against 0.83-0.85; not from more rows). Training only on generic edits leaves
Hebrew-specific edits at 0.63-0.65 against 0.89 when training on Hebrew-specific ones. clean_cj matches four_row. On the
real errors every trained encoder is at 0.60-0.63 pairs AUC (NLI models 0.51-0.53, Qwen3-8B as it is 0.61), with no
variant clearly better, and dense retrieval adds only 0.02. The remaining seeds and the Qwen runs are still running.

## The lead (24 Dec 2026)

**Goal set by the author:** a metric that detects real Hebrew LLM errors of the families the paper declares; not a
diagnostic paper. The title phrase "Does Not Transfer to Real Hebrew LLM Summaries" is to be removed.

**Two rules given by the author on 24 Dec 2026:**

1. The metric does not have to detect all LLM errors, only the Hebrew-related error types of the declared families.
   Real-error results are therefore reported on in-scope errors, with the out-of-scope ones beside them.
2. A promising lead is verified and validated (seeds, folds, controls) before it is reported; not "if it works".

### Why the old design fails (root cause)

- Not a threshold problem. Released verifier, median P(faithful): faithful Injected 0.999, injected negatives 0.000,
  the 333 real erroneous summaries 0.998, the 88 corrected summaries 0.998. Under 1% of real scores lie between 0.3 and 0.7.
- It reads a 2,400-token article with a whole summary, and one wrong word does not move the score.
- Its training lets it skip the article: an encoder that never reads the article reaches 0.996 on Injected (section 42).
- The real-error test is mixed. Reading of the 88 real errors against their evidence (by the assistant, without the
  models' scores for single items, not human-checked; `results/real_pair_reading.json`): 32 clear factual
  contradictions, 23 language-form errors that keep the fact (15 of them realise a declared Hebrew family: verb or noun
  gender, tense, construct state, root pattern, preposition, pronoun suffix; 8 are typos or garbled phrases), 33 arguable.
  In scope (declared family): 47. Out of scope: 41.

### The design

1. Split the summary into sentences.
2. Evidence for a sentence: the three article sentences with the highest cosine similarity of character n-gram TF-IDF
   vectors (2 to 5 characters), in article order (median 60 words).
3. Four-row training. For a faithful sentence s+ and its injected copy s- with evidence E: (E, s+) supported,
   (E, s-) not. When every changed span is a replacement and the faithful words occur in E, E' is E with these words
   replaced by the injected ones: (E', s-) supported, (E', s+) not. Each sentence carries both labels, so the sentence
   alone predicts nothing.
4. Loss: cross-entropy on every row, margin 2 on the logit difference within each evidence passage, and every fourth
   step the faithful sentence with another item's evidence as an unsupported row.
5. Data: 9,947 injected sentence pairs of dataset 9 (4,256 allow the four rows); 515 articles, none of them an article
   of the real erroneous summaries. Start: the released verifier. 3,000 steps of one item, learning rate 1e-5, seed 42.
   The real errors took no part in training or in choosing the checkpoint (last step).

### Results so far (one seed; sentence level)

| Measure | Released verifier, this input | After four-row training |
|---|---|---|
| Same sentence, two sources, 200 held-out items (AUC) | 0.72 | 0.92 |
| Injected sentence pairs (AUC) | 0.66 | 0.79 |
| 88 real errors (92 sentence pairs): erroneous / corrected flagged | 47% / 41% | 43% / 28%, gap 15 [5, 25] |
| In scope, declared families (47) | | 46% / 25%, gap 21 [6, 35] |
| Out of scope (41) | | 41% / 32%, gap 9 [-5, 23] |
| Clear factual only (32) | 47% / 38% | 47% / 22%, gap 25 [9, 44] |
| 5,531 real sentences (424 with a recorded error, 294 summaries), AUC | 0.45 | 0.57 (difference interval [0.08, 0.15]) |
| Lowest sentence of a summary is a recorded error (chance 12.9%) | 14.7% | 23.9% |
| Flagged: sentences with a recorded error / other sentences | 44% / 51% | 28.5% / 20.8% |

Old whole-summary verifier on the same pairs: 6.8% / 6.8%; in scope 8% / 8%; the two versions differ by more than
0.05 in no in-scope pair.

Untrained LLMs with the same evidence and sentence (probability of "yes" to "is every detail supported"):

| Reader | All 92: erroneous / corrected | In scope (47) | Clear factual (32) |
|---|---|---|---|
| DictaLM 3.0 1.7B Instruct | 45% / 35% | 52% / 35%, gap 17 [0, 32] | 56% / 34% |
| Qwen3 8B | 48% / 32% | 58% / 29%, gap 29 [17, 43] | 62% / 25% |
| Qwen3 14B | 58% / 41% | 67% / 46%, gap 21 [8, 34] | 72% / 41% |

### Checked and ruled out

- **Released multi-label detector (evidence-to-claim) as the detector:** highest family probability 0.98 for erroneous
  and for corrected sentences alike; flags 100% of both; unchanged when the evidence is edited or removed; its top
  family equals the labelled family in 15% of the real errors. It was trained on corrupted claims only. It needs
  retraining with supported sentences (20 families plus "none") on the four-row data.
- **Counting summary words absent from the article (no model):** the erroneous sentence has more such words in
  20 to 29% of pairs; faithful summaries rephrase too much.
- **Scoring against every article window and keeping the best:** false alarms fall (corrected flagged 28% to 11%) and
  detection falls as much (43% to 18%). Eight evidence sentences: AUC 0.63 against 0.61. Retrieval is not the main limit.
- **Evidence check:** the corrected words occur in the retrieved evidence for 64% of the pairs and somewhere in the
  article for 80%. Gap 23 points when they do, 3 when they do not.
- **Rank average of the encoder and the small Hebrew LLM:** 58% / 41%.
- **Training the small Hebrew LLM with adapters on the Mac:** stopped after 43 minutes before its first check; too slow
  locally. For the server.

### Limits

- One seed; single sentences only. With 20.8% of ordinary sentences flagged, the lowest-sentence score of a whole
  summary would flag most summaries. Whole-summary scoring at a matched false-alarm rate is not done.
- The in-scope sorting is the assistant's reading and needs the two human annotators
  (`docs/research_leads/human_annotation_88_pairs`; the page asks the same question).
- The corrections are LLM-written. In the larger test the other sentences were never checked and the recorded errors
  include arguable ones.
- The start model (released verifier) saw 74 articles of the real erroneous summaries in its own training.
- Sentence-level scoring is close to the claim-level detector that the advisor asked to drop; to be agreed with the advisor.

### Running on the Mac (24 Dec, from 09:40) and next

1. Encoder trained also on the real sentences of the other folds (weak labels from the findings catalog), five folds.
2. Seeds 13 and 7 of the injected-only training.
3. Encoder trained also on the real pairs of the other folds, five folds.
4. Next: training errors that look like real ones (fluent minimal edits by a local LLM; swaps with another name or
   number of the same article); a stronger reader on the server; the multi-label version; whole-summary scoring.

### Paper copies (in Downloads, not in the repository)

- v14: diagnostic framing with the server results.
- v15: title "MorphEvalHeb: Why a Factuality Metric Trained on Injected Errors Misses Real Hebrew LLM Errors, and a
  Source-Dependent Fix"; the new design in the abstract, RQ3, conclusion, limitations and a new appendix section.
  It reports the "clear factual" split (47% / 22%).
- v16 (planned, approved by the author): the in-scope split, seeds and out-of-fold results.

## Screened real-error set (24 Dec)

`real_test_subsets/`: the 525 recorded errors screened down to 416 candidates, with the judge test and the checks. See its README.

## Files

| File | What it does |
|---|---|
| `build_evidence_rows.py` | Evidence retrieval and the four-row items from dataset 9 (`evq_train.csv`, `evq_validation.csv`, `evq_real_pairs.csv`) |
| `train.py` | Training and the checks. `BACKEND=llm` uses a causal LLM with low-rank adapters. `HOLD_FOLD` with `REAL_REP` adds the real pairs of the other folds; with `REAL_SENT` the real sentences of the other folds. `EVAL_ONLY=1` scores the start model |
| `build_real_sentence_test.py`, `score_real_sentence_test.py` | The larger real test: sentences with a recorded error against the other sentences of the same summaries |
| `zero_shot_llm_reader.py` | An untrained LLM as the reader of evidence and sentence |
| `multilabel_detector_on_real_pairs.py` | The released multi-label detector on the real pairs |
| `all_windows_scoring.py`, `absent_word_baseline.py` | The two ideas that were ruled out |
| `aggregate.py` | Seeds and out-of-fold results, in scope and out of scope, with intervals |
| `results/` | Scores per item (ids and probabilities), logs, and `real_pair_reading.json` (the sorting of the 88 errors) |

The scripts were run from a working folder outside the repository; the copies here have the local paths replaced by
paths relative to the repository and were syntax-checked, not rerun. They read and write their data files in the
current folder. `real_error_summaries.csv` and the dataset CSVs are not in the repository.
