# Experiment 13 on the GPU server: first results (24 Dec 2026, 18:20)

**Status: partial.** 23 finished runs: the main method and its main ablation with 3 seeds each, the clean start with
1 seed, the training on real pairs with 13 of 15 folds, and the 3 untrained NLI baselines. The other ablations, the
family runs, the real-sentence folds, the clean start on real pairs and the retrieval test are still queued on the server.
This folder will be completed when the queue ends. The final tables go to `../RESULTS.md` (written by `./run.sh aggregate`).

## What the experiment asks

The verifier reads **one summary sentence and its evidence** (three article sentences) instead of a whole summary with
a 2,400-token article. Training is designed so that the label depends only on the evidence:

- **four_row (the method):** for a faithful sentence s+, its injected copy s- and evidence E, the rows are (E, s+)
  supported, (E, s-) not, and with E' = E edited so that it states s-: (E', s-) supported, (E', s+) not. Every sentence
  carries both labels, so the sentence alone predicts nothing.
- **two_row (the main ablation):** the same items and steps without the edited-evidence rows.
- **clean_cj:** four_row started from a whole-summary model (experiment 8, CJ seed 42) that never saw the articles of the
  real errors, instead of from the released verifier.
- **real_pairs:** four_row plus the real error pairs of 4 of the 5 folds (each 4 times); scored on the held-out fold.
- **base_\*:** existing Hebrew and multilingual NLI models on the same input, no training.

The full description of the design and of every arm is in `../../README.md` (the experiment) and `../../gpu_server/README.md`
(the server script).

## Configuration

| | |
|---|---|
| Code | branch `updatev1`. Runs at 9179da8 and 3ce6c74; the baselines rerun at 8bd21ac (`CODE_COMMIT.txt`). 0f3b0f7 and 8bd21ac change training only for `evidence_only`, so the finished runs keep their results (see "Code versions" below) |
| Script | `../../train.py`, started by `../../gpu_server/run.sh <arm> <seed or fold>` |
| Start checkpoint | released verifier `NLI-hebrew-binary-correctness-metric` (NeoDictaBERT, 2 classes, class 1 = faithful); `clean_cj`: `verifier_CJ_seed42` of experiment 8 |
| Input | evidence (3 article sentences, character 2-5-gram TF-IDF cosine, in article order) + sentence, max 512 tokens |
| Optimiser | AdamW, learning rate 1e-5, weight decay 0.01, warm-up 200 steps, linear decay to 10% |
| Loss | cross-entropy on every row + margin 2 on the logit difference within each evidence passage; every 4th step one row of the faithful sentence with another item's evidence (unsupported) |
| Steps | 3,000 items (four_row, two_row, clean_cj); 4,000 (real_pairs); one item per step; the model after the last step is evaluated (no checkpoint selection) |
| Seeds | 42, 13, 7 (seed arms); real_pairs: folds 0-4 for seeds 42 and 13, folds 0-2 for seed 7 |
| Hardware | RTX 6000 Ada 48 GB (two queues share one GPU) and RTX 4090 24 GB; NLI baselines on an RTX 2080 Ti 11 GB |
| Time per run | four_row / two_row 11-17 min; real_pairs 14-21 min on the shared RTX 6000, 8 min on the 4090; baselines 5 min for all three |
| Weights | not kept (the runs write scores and logs only) |

### Data

Built on the server with `./run.sh prepare` at 3ce6c74. The CSVs hold article text, so they are not committed; their
MD5 checksums and row counts are in `DATA_CHECKSUMS.txt`.

| File | Rows | What |
|---|---|---|
| `evq_train.csv` | 9,947 | injected sentence pairs of dataset 9 with evidence; 4,256 allow the four rows; 515 articles, none of a real error |
| `evq_validation.csv` | 1,026 | held-out items (the two-sources test uses the 123 distinct four-row items) |
| `evq_real_pairs.csv` | 92 | sentence pairs of the 88 real errors (erroneous and corrected version) |
| `real_folds.csv` | 207 | the article-level folds of the real errors (from `thesisdatasets/finetune_datasets/8_real_error_pairs`) |
| `real_sent_test.csv` | 5,531 | sentences of 294 real LLM summaries; 424 hold a recorded error |
| `faithful_sent_test.csv` | 1,962 | sentences of 201 human reference summaries (the false-alarm side of the summary-level test) |
| `single_edit_test.csv` | 200 | one wrong word in a faithful sentence, 10 kinds of edit (214 built, 200 kept) |
| `real_pairs_articles.csv` | 92 | the real pairs with their whole articles (for the retrieval test, not yet run) |

## Results

Full tables, as written by `aggregate_arms.py`: `RESULTS_TABLES.md`. Summary-level test: `SUMMARY_LEVEL.md`.

### 1. Same sentence, two sources (held-out injected items, 123 distinct)

Does the model accept a sentence against the original evidence and reject it against the edited evidence (and the reverse)?

| Run | All | Names, numbers, negation | Hebrew-specific edits |
|---|---|---|---|
| Released verifier before training | 0.71 | 0.77 | 0.59 |
| base NLI models (3) | 0.58-0.63 | | |
| **four_row** seeds 42 / 13 / 7 | **0.918 / 0.902 / 0.889** | 0.950 / 0.949 / 0.936 | **0.890 / 0.873 / 0.849** |
| two_row seeds 42 / 13 / 7 | 0.834 / 0.828 / 0.836 | 0.900 / 0.887 / 0.911 | 0.758 / 0.762 / 0.754 |
| clean_cj seed 42 | 0.894 | 0.945 | 0.808 |
| real_pairs (13 folds) | 0.896-0.917 | 0.947-0.968 | 0.850-0.880 |

four_row minus two_row, per seed: all +0.084 / +0.074 / +0.053; Hebrew-specific +0.132 / +0.111 / +0.095.

### 2. The 88 real errors (92 sentence pairs)

| Run | Pairs AUC | Erroneous flagged when 20% of corrected are | Erroneous below corrected |
|---|---|---|---|
| base NLI models | 0.51-0.53 | 17-25% | 51-55% |
| Released verifier before training | 0.53 | | |
| **four_row** (3 seeds) | 0.61 (0.622 / 0.615 / 0.603) | 35% | 64% |
| two_row (3 seeds) | 0.62 (0.614 / 0.615 / 0.622) | 33% | 72% |
| clean_cj (1 seed) | 0.63 | 35% | 70% |
| real_pairs, out-of-fold, seed 42 / 13 / 7 | 0.61 / 0.61 / 0.58 | 30 / 33 / 30% | 59 / 59 / 61% |

Held-out fold AUC of the real_pairs runs, fold by fold: seed 42 0.64, 0.55, 0.59, 0.63, 0.62; seed 13 0.68, 0.60, 0.54, 0.71, 0.58;
seed 7 0.63, 0.58, 0.54 (15 to 20 pairs per fold, so single folds are noisy).

In scope (47 errors of a declared family) against out of scope (41), erroneous / corrected flagged at 0.5:
four_row 58 / 32 against 45 / 36; two_row 57 / 31 against 49 / 41. The split into families is the authors' own reading
(`../../results/real_pair_reading.json`) and has no human check.

### 3. One wrong word in a faithful sentence (200 edits)

AUC of faithful above edited: four_row 0.82 (3 seeds 0.82-0.83), two_row 0.85-0.86, clean_cj 0.81, real_pairs 0.81-0.84,
base NLI 0.54-0.57. By kind (four_row, edited / faithful flagged, %): number 88 / 11, gender 81 / 14, letter swap 81 / 18,
entity 78 / 14, pronoun suffix 70 / 19, tense 69 / 11, root pattern 67 / 12, construct 53 / 40, definiteness 40 / 28,
prefix 27 / 27. The construct (5 items) and prefix (15) rows are small.

### 4. Summary level (294 real LLM summaries against 201 human reference summaries)

Lowest sentence score per summary; the threshold is set so that 5% (or 10%) of the reference summaries are flagged.

| Run | Flagged at 5% false alarms | at 10% | AUC | Lowest sentence holds the error |
|---|---|---|---|---|
| four_row (3 seeds) | 15.6-20.4% | 22.1-26.5% | 0.612 | 25.5-26.9% |
| two_row (3 seeds) | 16.0-18.7% | 21.8-29.6% | 0.654 | 24.1-30.6% |
| clean_cj (1 seed) | 19.7% | 27.6% | 0.624 | 20.7% |

The reference summaries are human-written and the real ones LLM-written, so part of the difference can be style.
Chance for "lowest sentence holds the error" is 12.9%.

### 5. Controls

- **Evidence alone** (the sentence replaced by "-"; 0.5 = the evidence alone says nothing): 0.56-0.60 in every arm. Small,
  so the two-sources result is not explained by a trace the edit leaves in the evidence. The proper probe (`evidence_only`,
  a classifier trained on the evidence alone) is still queued.
- **Same evidence for both versions of a real error** (no retrieval difference between them): four_row AUC 0.63, two_row
  0.62. The real_pairs value (0.78-0.81) includes the training folds and is not a held-out result.
- **Class order of the start checkpoints:** both checkpoints have no `id2label` in their config (default order, class 1 =
  faithful), and every run starts above 0.45 on the injected pairs (clean_cj 0.67), so no checkpoint is reversed.

## Conclusions so far

1. **The four-row training does what it was built for, on every seed.** On held-out injected items it raises the
   same-sentence two-sources AUC from 0.71 (released verifier) to 0.89-0.92, and beats the two-row ablation by
   0.05-0.08, by 0.10-0.13 on Hebrew-specific edits. The seed-42 value of the Mac run (0.92) is reproduced (0.918).
2. **Every trained arm beats every untrained NLI model on the real errors** (pairs AUC 0.58-0.63 against 0.51-0.53;
   35% against 17-25% of the errors flagged at a matched 20% false-alarm rate).
3. **On the real errors, four_row does not beat two_row.** Pairs AUC 0.61 against 0.62, summary-level AUC 0.61
   against 0.65, one wrong word 0.82 against 0.85. The edited-evidence rows help on the injected test but do not
   carry over to real errors so far. A claim that the four rows improve real-error detection is not supported by these runs.
4. **Training on real pairs does not raise the held-out real-error result** (out-of-fold 0.58-0.61 against 0.61 without).
   88 errors in 5 folds are too few to learn from, or the errors of one fold do not resemble those of the others.
5. **The clean start (clean_cj) is as good as the released start** on the real errors (0.63, one seed) and slightly
   weaker on Hebrew-specific two-sources items (0.81 against 0.85-0.89). Seeds 13 and 7 are running.
6. **Weak spots:** prefix and definiteness edits are near chance (edited flagged about as often as faithful);
   construct state is weak on 5 items. Names, numbers, gender and letter swaps are caught 78-88% of the time.
7. **Absolute level is low:** at 5% false alarms on whole summaries, 16-20% of the real erroneous summaries are flagged.

For the paper: point 1 supports the design claim on injected data; points 3 and 4 must be reported as they are.
The ablations still running (two_row_matched with the same number of rows, two_row_ce, no_margin, no_unrelated), the
family runs and the retrieval test decide whether a stronger claim on real errors is possible.

## Code versions

The runs started at 9179da8 (16:28); the pulls of 3ce6c74 and 8bd21ac reached the server during the queue. Changes
between them that touch the finished runs:

- 3ce6c74: `prepare` builds the three extra test files (here built by hand earlier with the same scripts; same files).
- 0f3b0f7: the `evidence_only` training changed (not run yet); new diagnostics (`labels of the start checkpoint`,
  `evidence_only_by_edit`); the baselines score the one-wrong-word test; `aggregate_arms.py` and `summary_level.py`
  report per-seed and per-fold values. Training of four_row, two_row, clean_cj and real_pairs is unchanged, so these runs
  were kept (the README advises deleting runs from older code; that is about runs from before 9179da8, which lack the
  controls; these have them). They lack only the `evidence_only_by_edit` breakdown.
- The 3 baselines were rerun at 8bd21ac for the one-wrong-word test; the earlier outputs are in `superseded_baselines_3ce6c74/`.
- The tables here were made with the 8bd21ac versions of `aggregate_arms.py` and `summary_level.py`.

## Files

| Path | What |
|---|---|
| `RESULTS_TABLES.md` | output of `aggregate_arms.py runs ../../results/real_pair_reading.json` |
| `SUMMARY_LEVEL.md` | output of `summary_level.py runs` |
| `runs/<run>/log.jsonl` | every evaluation (step 0 and the last step) with all the measures |
| `runs/<run>/console.log` | the training output |
| `runs/<run>/real_scores_step*.csv` | P(supported) of the corrected and the erroneous sentence of each real pair (`fid, fold, family, cor, err`) |
| `runs/<run>/real_same_evidence_step*.csv` | the same pairs, both versions scored against the same evidence |
| `runs/<run>/real_sent_all_step*.csv` | the 5,531 real sentences (`sid, doc_id, finding_id, y, p`) |
| `runs/<run>/faithful_sent_step*.csv` | the 1,962 reference-summary sentences (`sid, p`) |
| `runs/<run>/single_edit_step*.csv` | the one-wrong-word test (`unit_id, kind, cor, err`) |
| `superseded_baselines_3ce6c74/` | the first baseline run, without the one-wrong-word test |
| `DATA_CHECKSUMS.txt`, `CODE_COMMIT.txt` | data checksums and row counts; code commit on the server at export |
| `logs/` | step logs of the server queues (M, M2, M3, M4: arms; N: real-error folds; O: extra seeds on the 4090). Private names replaced by placeholders |
| `runner/` | the queue scripts that ran these steps, and the tmux launcher |

To reproduce one run: `cd gpu_server && RELEASED=<released verifier> ./run.sh prepare && ./run.sh four_row 42`, then
`./run.sh aggregate`.
