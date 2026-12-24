# Experiment 13 on the GPU server: results so far (24 Dec 2026, 19:58)

**Status: partial, 42 finished runs.** Second snapshot of the server run; the first (18:20, 23 runs) was commit 750512c.

| Done | Still running or queued |
|---|---|
| four_row, two_row, clean_cj: 3 seeds each | two_row_matched, two_row_ce, no_margin: seeds 13 and 7; no_unrelated: all 3 seeds |
| two_row_matched, two_row_ce, no_margin: seed 42 | four_row_long, evidence_only (1 seed each) |
| fam_generic, fam_hebrew, fam_both: seeds 42 and 13 | fam_*: seed 7 |
| real_pairs: 5 folds for seeds 42, 13 and 7 | real_sent folds 3-4, real_both folds 2-4 |
| real_sent folds 0-2, real_both folds 0-1 | clean_cj_real_pairs: 5 folds |
| 3 NLI baselines; retrieval test (four_row_keep + BGE-M3) | qwen_zero (full), speed (Qwen batch 16), Qwen smoke test, qwen_four_row (3 seeds) |
| speed (encoder, Qwen batch 1); Qwen3-8B step-0 evaluation | reworded (needs a Hebrew reader first) |

This folder is replaced by the final snapshot when the queue ends; the final tables go to `../RESULTS.md`.

## What the experiment asks

The verifier reads **one summary sentence and its evidence** (three article sentences) instead of a whole summary with a
2,400-token article, and is trained so that the label depends only on the evidence. Each arm changes one thing:

| Arm | What changes | Question |
|---|---|---|
| `four_row` | the method: (E, s+) yes, (E, s-) no, (E', s-) yes, (E', s+) no, where E' is E edited to state s- | main result |
| `two_row` | no edited-evidence rows, same items and steps | is the gain from the counterfactual evidence? |
| `two_row_matched` | two_row with 4,760 steps (as many rows as four_row) | or only from seeing more rows? |
| `two_row_ce` | two_row with cross-entropy only (no margin) | plain sentence-level training |
| `no_margin` | four_row without the ranking loss | what the margin adds |
| `no_unrelated` | four_row without the unrelated-evidence rows | what those rows add (running) |
| `clean_cj` | four_row from the experiment 8 whole-summary model (never saw the real-error articles) | is the start checkpoint's overlap with 74 real-error articles a problem? |
| `fam_generic` / `fam_hebrew` / `fam_both` | 400 four-row + 500 two-row items with only generic edits (names, numbers, negation), only Hebrew-specific edits, or half each | does the Hebrew-specific data matter? |
| `real_pairs` / `real_sent` / `real_both` | the real errors of 4 folds added to training (pairs, single sentences, both); scored on the 5th | does training on real errors help? |
| `base_*` | HEntailment, HebNLI, mDeBERTa-XNLI as they are, same input | is the gain only from the short input? |
| `retrieval` | evidence from a dense retriever (BGE-M3) or dense + TF-IDF | is retrieval the bottleneck? |
| `qwen_*`, `speed` | Qwen3-8B on the same input (as it is; with four-row adapter training); time and memory | does a large LLM do better? |

Full description: `../../README.md` (the experiment) and `../../gpu_server/README.md` (the server script).

## Configuration

### Models (configs in `model_configs/`, no weights)

| Model | Architecture | Size | Use |
|---|---|---|---|
| Released verifier `NLI-hebrew-binary-correctness-metric` | NeoBERT (`dicta-il/neodictabert`) for sequence classification: 28 layers, hidden 768, 12 heads, FFN 3,072, vocabulary 128,000, 2 classes (class 1 = faithful, default label order) | 0.36B | start of every arm except clean_cj |
| `verifier_CJ_seed42` (experiment 8) | same architecture | 0.36B | start of clean_cj |
| Qwen3-8B | decoder, 36 layers, hidden 4,096, 32 query / 8 key-value heads, FFN 12,288, bf16 | 8.2B | qwen arms: the answer is the logit of "כן" against "לא" after a Hebrew yes/no prompt; adapters LoRA r 16, alpha 32, dropout 0.05 on all attention and MLP projections |

### Training (`../../train.py`, started by `../../gpu_server/run.sh <arm> <seed or fold>`)

| | |
|---|---|
| Input | evidence (3 article sentences, character 2-5-gram TF-IDF cosine, in article order) + sentence, max 512 tokens |
| Optimiser | AdamW, learning rate 1e-5 (Qwen 5e-5), weight decay 0.01, warm-up 200 steps, linear decay to 10% |
| Loss | cross-entropy on every row + margin 2 on the logit difference within each evidence passage; every 4th step one row of the faithful sentence with another item's evidence (unsupported) |
| Steps | 3,000 items (seed arms), 4,760 (two_row_matched), 4,000 (fold arms), 7,500 (four_row_long); one item per step; the model after the last step is evaluated |
| Seeds and folds | 42, 13, 7; folds are article-level (`real_folds.csv`) |
| Precision | encoder float32; Qwen bf16 with float32 adapters |
| Environment | shared conda env: Python 3.10.16, torch 2.6.0+cu124, transformers 4.49.0. Qwen arms: a separate venv on the same Python with transformers 4.56.2, peft 0.21.3, accelerate 1.4.0 (`ENVIRONMENT.txt`) |
| Hardware | RTX 6000 Ada 48 GB (2-3 runs share one GPU), RTX 4090 24 GB, RTX 2080 Ti 11 GB (fam_* runs; with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, peak 9.7 GB) |
| Time per run | 11-22 min on the shared RTX 6000, 8 min on the 4090, 12 min on the 2080 Ti; baselines 5 min; retrieval 7 min |
| Code | branch `updatev1`; runs at 9179da8 to 8bd21ac (`CODE_COMMIT.txt`, "Code versions" below) |

### Data

Built on the server with `./run.sh prepare`. The CSVs hold article text and are not committed; MD5 checksums and row
counts are in `DATA_CHECKSUMS.txt`.

| File | Rows | What |
|---|---|---|
| `evq_train.csv` | 9,947 | injected sentence pairs of dataset 9 with evidence; 4,256 allow the four rows; 515 articles, none of a real error |
| `evq_validation.csv` | 1,026 | held-out items (the two-sources test uses the 123 distinct four-row items: 62 generic, 38 Hebrew-specific) |
| `evq_real_pairs.csv` | 92 | sentence pairs of the 88 real errors (erroneous and corrected version) |
| `real_folds.csv` | 207 | article-level folds of the real errors |
| `real_sent_test.csv` | 5,531 | sentences of 294 real LLM summaries; 424 hold a recorded error |
| `faithful_sent_test.csv` | 1,962 | sentences of 201 human reference summaries |
| `single_edit_test.csv` | 200 | one wrong word in a faithful sentence, 10 kinds of edit |
| `real_pairs_articles.csv` | 92 | the real pairs with their whole articles (retrieval test) |

## Results

Full tables from the experiment's own scripts: `RESULTS_TABLES.md` (`aggregate_arms.py`), `SUMMARY_LEVEL.md`
(`summary_level.py`), `RETRIEVAL.md`, `SPEED_partial_encoder_only.md`.

### 1. Same sentence, two sources (123 held-out injected items)

Does the model accept a sentence against the original evidence and reject it against the edited evidence (and the reverse)?

| Run | All | Names, numbers, negation (62) | Hebrew-specific edits (38) |
|---|---|---|---|
| Released verifier before training | 0.71 | 0.77 | 0.59 |
| base NLI models | 0.58-0.63 | | |
| Qwen3-8B as it is (step 0 of the smoke test) | 0.75 | 0.83 | 0.65 |
| **four_row** seeds 42 / 13 / 7 | **0.918 / 0.902 / 0.889** | 0.950 / 0.949 / 0.936 | **0.890 / 0.873 / 0.849** |
| two_row seeds 42 / 13 / 7 | 0.834 / 0.828 / 0.836 | 0.900 / 0.887 / 0.911 | 0.758 / 0.762 / 0.754 |
| two_row_matched (seed 42, as many rows as four_row) | 0.834 | 0.906 | 0.751 |
| two_row_ce (seed 42) | 0.847 | 0.918 | 0.765 |
| no_margin (seed 42) | 0.903 | 0.953 | 0.842 |
| clean_cj seeds 42 / 13 / 7 | 0.894 / 0.911 / 0.894 | 0.945 / 0.959 / 0.939 | 0.808 / 0.864 / 0.829 |
| fam_generic seeds 42 / 13 | 0.798 / 0.809 | 0.923 / 0.930 | **0.626 / 0.646** |
| fam_hebrew seeds 42 / 13 | 0.863 / 0.860 | 0.864 / 0.867 | **0.885 / 0.887** |
| fam_both seeds 42 / 13 | 0.893 / 0.886 | 0.942 / 0.934 | 0.847 / 0.859 |
| real_pairs (15 folds), real_sent, real_both | 0.888-0.917 | 0.944-0.968 | 0.816-0.880 |

### 2. The 88 real errors (92 sentence pairs)

| Run | Pairs AUC | Erroneous flagged when 20% of corrected are | In scope (47) err / corr flagged | Out of scope (41) |
|---|---|---|---|---|
| base NLI models | 0.51-0.53 | 17-25% | | |
| Released verifier before training | 0.53 | | | |
| Qwen3-8B as it is (step 0) | 0.61 | | | |
| **four_row** (3 seeds) | 0.61 (0.622 / 0.615 / 0.603) | 35% | 58 / 32 | 45 / 36 |
| two_row (3 seeds) | 0.62 (0.614 / 0.615 / 0.622) | 33% | 57 / 31 | 49 / 41 |
| two_row_matched / two_row_ce / no_margin (seed 42) | 0.61 / 0.61 / 0.60 | 29 / 40 / 32% | | |
| clean_cj (3 seeds) | 0.63 (0.627 / 0.636 / 0.619) | 34% | 52 / 27 | 39 / 29 |
| fam_generic (2 seeds) | 0.55 | 26% | 23 / 16 | 26 / 22 |
| fam_hebrew (2 seeds) | 0.60 | 34% | 48 / 30 | 45 / 36 |
| fam_both (2 seeds) | 0.61 | 34% | 48 / 28 | 32 / 28 |
| real_pairs, out-of-fold, seeds 42 / 13 / 7 | 0.61 / 0.61 / 0.60 | 30 / 33 / 30% | | |
| real_sent (3 of 5 folds), real_both (2 of 5), out-of-fold | 0.57 / 0.60 | 30 / 28% | | |

Held-out fold AUCs are noisy (15 to 20 pairs per fold): real_pairs 0.54-0.71, real_sent 0.54-0.61, real_both 0.57-0.66.
The split into in scope and out of scope is the authors' reading (`../../results/real_pair_reading.json`), not human-checked.

**Retrieval** (`RETRIEVAL.md`; four_row_keep seed 42 and the released verifier, both on sentence input, 92 pairs):

| Retrieval | Corrected words found in the evidence | four_row_keep AUC | Released verifier AUC |
|---|---|---|---|
| character TF-IDF (the paper's) | 58% | 0.61 | 0.53 |
| dense (BGE-M3) | 55% | 0.63 | 0.54 |
| hybrid (sum of ranks) | 57% | 0.63 | 0.54 |

### 3. One wrong word in a faithful sentence (200 edits; AUC faithful above edited)

four_row 0.82-0.83, two_row 0.85-0.87, two_row_matched 0.85, two_row_ce 0.83, no_margin 0.82, clean_cj 0.82-0.83,
**fam_generic 0.65-0.67, fam_hebrew 0.80-0.83**, fam_both 0.78, fold arms 0.80-0.84, base NLI 0.54-0.57. By kind
(four_row, edited / faithful flagged, %): number 88 / 11, gender 81 / 14, letter swap 81 / 18, entity 78 / 14, pronoun
suffix 70 / 19, tense 69 / 11, root pattern 67 / 12, construct 53 / 40 (5 items), definiteness 40 / 28, prefix 27 / 27 (15 items).
fam_generic catches numbers (83%) and entities (67%) but almost no Hebrew-form edits (gender 26%, letter swap 17%,
pronoun suffix 8%, tense 6%).

### 4. Summary level (294 real LLM summaries against 201 human reference summaries; lowest sentence score)

| Run | Flagged at 5% false alarms | at 10% | AUC | Lowest sentence holds the error (chance 12.9%) |
|---|---|---|---|---|
| four_row (3) | 15.6-20.4% | 22.1-26.5% | 0.612 | 25.5-26.9% |
| two_row (3) | 16.0-18.7% | 21.8-29.6% | 0.654 | 24.1-30.6% |
| two_row_ce (1) | 20.7% | 26.5% | 0.653 | 23.1% |
| two_row_matched (1) | 13.9% | 25.9% | 0.641 | 25.2% |
| no_margin (1) | 7.5% | 15.3% | 0.593 | 25.9% |
| clean_cj (3) | 13.6-19.7% | 22.1-28.2% | 0.625 | 20.7-25.2% |
| fam_generic / fam_hebrew / fam_both (2 each) | 10.9-11.9 / 15.6-17.0 / 14.3-17.3% | | 0.602 / 0.632 / 0.594 | |
| real_sent (3 folds, 176 summaries) / real_both (2 folds, 115) | 15.3 / 7.0% | 21.6 / 15.7% | 0.575 / 0.554 | 27.3 / 25.2% |

Reference summaries are human-written and the real ones LLM-written, so part of the difference can be style.

### 5. Cost (`SPEED_partial_encoder_only.md`; 400 real sentences on an RTX 6000 Ada)

| Model | Batch | Sentences per second | Peak GPU memory |
|---|---|---|---|
| Encoder (0.36B) | 1 / 16 | 32.6 / 68.3 | 1.4 / 1.8 GB |
| Qwen3-8B | 1 | 8.5 | 15.8 GB |

The Qwen batch-16 row ran out of memory beside another run and is queued again on a free GPU.

### 6. Controls

- **Evidence alone** (sentence replaced by "-"; 0.5 = says nothing): 0.54-0.60 in every arm, 0.51 for Qwen. The
  two-sources result is not explained by a trace of the edit in the evidence. The trained probe (`evidence_only`) is queued.
- **Same evidence for both versions of a real error:** four_row 0.63, two_row 0.62, clean_cj 0.63, Qwen 0.63 (fold
  arms 0.64-0.81 include their training folds and are not held-out values).
- **Class order** of both start checkpoints is the default (class 1 = faithful); every run starts above 0.45 on the
  injected pairs, and the label check added in 0f3b0f7 passes.
- **Reproducibility:** four_row_keep (seed 42, the 4090) and four_row seed 42 (the RTX 6000) are the same configuration
  and give 0.903 and 0.918 on the two-sources test and 0.611 and 0.622 on the real pairs: GPU non-determinism is about
  as large as the seed spread.

## Conclusions so far

1. **The four-row training does what it was built for.** Two-sources AUC 0.89-0.92 on every seed, against 0.71 before
   training, 0.83-0.85 for every two-row variant, 0.75 for Qwen3-8B as it is and 0.58-0.63 for NLI models. The gain over
   two_row (+0.05-0.08; +0.10-0.13 on Hebrew-specific edits) is not from more rows: two_row_matched, with as many rows,
   stays at 0.83.
2. **The Hebrew-specific injected data is what teaches Hebrew-specific errors** (new, 2 seeds each). Trained only on
   generic edits, the model reaches 0.63-0.65 on Hebrew-specific two-sources items and 0.65-0.67 on one wrong word;
   trained only on Hebrew-specific edits, 0.89 and 0.80-0.83. Generic-only training is also the worst on the real
   errors (0.55 against 0.60-0.61). This supports the paper's case for Hebrew-specific error families.
3. **The margin loss adds little on the injected test** (no_margin 0.90 against 0.92 for seed 42); one seed only.
4. **The start checkpoint is not a problem.** clean_cj, which never saw the real-error articles, matches four_row on
   every measure (3 seeds; real pairs 0.63 against 0.61).
5. **On the real errors, every trained encoder lands at 0.60-0.63**, against 0.51-0.53 for NLI models, and no variant
   is clearly better: four_row does not beat two_row (0.61 against 0.62), and training on real pairs or real sentences
   does not raise the out-of-fold result (0.57-0.61). Qwen3-8B as it is also reaches 0.61.
6. **Retrieval is not the bottleneck:** dense or hybrid retrieval gives +0.02 (0.63 against 0.61), within noise on 92 pairs.
7. **Absolute detection is low:** 14-21% of the real erroneous summaries flagged at 5% false alarms on whole summaries.
8. **Weak spots:** prefix and definiteness edits stay near chance in every arm.
9. **Cost:** at batch 1 the encoder is about 4 times faster than Qwen3-8B (32.6 against 8.5 sentences per second;
   68 with batch 16, the Qwen batch-16 figure is still to come) and needs about a ninth of the memory (1.8 against 15.8 GB).

For the paper: points 1, 2 and 4 support the design and the Hebrew-specific data on controlled tests; point 5 must be
reported as it is: the method does not yet improve detection of real LLM errors over simpler training, and a zero-shot
8B LLM matches it there. The remaining ablation seeds, evidence_only, qwen_zero (full) and qwen_four_row complete the picture.

## Code versions

Runs started at 9179da8 (16:28); 3ce6c74 and 8bd21ac reached the server during the queue. Training of every finished
arm except `evidence_only` (not run yet) is the same in all three, so the runs were kept (the README advice to delete
older runs is about runs from before 9179da8). Runs from 18:21 on also log `evidence_only_by_edit` and the start
checkpoint's labels. The 3 baselines were rerun at 8bd21ac for the one-wrong-word test (first run in
`superseded_baselines_3ce6c74/`). The tables were made with the 8bd21ac scripts.

**Known issue in the code (reported, not changed):** with `qwen_zero` (EVAL_ONLY), `train.py` leaves every Qwen weight
trainable and then casts them to float32 (about 33 GB instead of 16 GB), so the run fails beside another run on a 48 GB
GPU. Freezing the weights when EVAL_ONLY is set would fix it. qwen_zero is queued on a free GPU instead.

## Files

| Path | What |
|---|---|
| `RESULTS_TABLES.md`, `SUMMARY_LEVEL.md` | outputs of `aggregate_arms.py runs ../../results/real_pair_reading.json` and `summary_level.py runs` |
| `RETRIEVAL.md` | output of `./run.sh retrieval` |
| `SPEED_partial_encoder_only.md` | output of `./run.sh speed` up to the Qwen batch-16 row (out of memory) |
| `runs/<run>/log.jsonl` | every evaluation (step 0 and the last step) with all the measures |
| `runs/<run>/console.log` | training output |
| `runs/<run>/real_scores_step*.csv` | P(supported) of the corrected and the erroneous sentence of each real pair (`fid, fold, family, cor, err`) |
| `runs/<run>/real_same_evidence_step*.csv` | the same pairs, both versions against the same evidence |
| `runs/<run>/real_sent_all_step*.csv`, `real_sent_heldout_step*.csv` | real summary sentences (`sid, doc_id, finding_id, y, p`) |
| `runs/<run>/faithful_sent_step*.csv` | reference-summary sentences (`sid, p`) |
| `runs/<run>/single_edit_step*.csv` | one wrong word (`unit_id, kind, cor, err`) |
| `runs/<run>/done` | empty marker that `aggregate_arms.py` needs |
| `qwen_smoke_step0/` | the step-0 evaluation of Qwen3-8B as it is (from the smoke test, before its training ran out of memory) |
| `model_configs/` | config.json of the released verifier, the clean_cj start, a trained four_row model and Qwen3-8B |
| `superseded_baselines_3ce6c74/` | the first baseline run, without the one-wrong-word test |
| `DATA_CHECKSUMS.txt`, `CODE_COMMIT.txt`, `ENVIRONMENT.txt` | data checksums and row counts, code commit, library versions |
| `logs/`, `runner/` | server queue logs and queue scripts (M*: arms; N: real-error folds; O: extra seeds and retrieval on the 4090; Q: fam_* on the 2080 Ti; QS, QS2, QT: Qwen). Private names replaced by placeholders |

To reproduce one run: `cd gpu_server && RELEASED=<released verifier> ./run.sh prepare && ./run.sh four_row 42`, then
`./run.sh aggregate`. Qwen arms: `PYTHON=<python with transformers>=4.51 and peft> ./run.sh qwen_zero`.
