# Experiment 13 on the GPU server: full results (24-25 Dec 2026)

**Status: complete except `qwen_four_row` and `reworded`.** 85 finished runs, from code 9179da8 to 0dea559
(`CODE_COMMIT.txt`). This replaces the two partial snapshots of the same server run (commits 750512c and b2ad8a1).

| Done | Not done |
|---|---|
| four_row, two_row, two_row_matched, two_row_ce, no_margin, no_unrelated, clean_cj: 3 seeds each | `qwen_four_row`: the 3 seeds ran out of memory on a whole 48 GB GPU: seed 42 before step 1,000, seed 13 after step 1,000, seed 7 after step 2,000 (partial results below, in `failed_runs/`) |
| fam_generic, fam_hebrew, fam_both; nli_start, nli_start_two_row; nli_fam_generic, nli_fam_hebrew, nli_fam_both: 3 seeds each | `reworded`: needs a Hebrew reader to check the LLM rewordings first |
| four_row_fluent (3 seeds, after `./run.sh fluent`), four_row_long, evidence_only, four_row_keep (1 seed each) | |
| real_pairs (5 folds × seeds 42, 13, 7), real_sent, real_both, clean_cj_real_pairs (5 folds each) | |
| 3 NLI baselines, qwen_zero, retrieval (with the oracle row), speed, Qwen smoke test | |

## What the experiment asks

A verifier reads **one summary sentence with its evidence** (three article sentences) and is trained so that the label
depends only on the evidence. Each arm changes one thing:

| Arm | What changes | Question |
|---|---|---|
| `four_row` | the method: (E, s+) yes, (E, s-) no, (E', s-) yes, (E', s+) no, where E' is E edited to state s- | main result |
| `two_row`, `two_row_matched`, `two_row_ce` | no edited-evidence rows; the same with as many rows as four_row; the same with cross-entropy only | is the gain from the counterfactual evidence? |
| `no_margin`, `no_unrelated` | four_row without the ranking loss; without the unrelated-evidence rows | what the other loss parts add |
| `four_row_long` | 7,500 steps instead of 3,000 | convergence |
| `clean_cj` | start from the experiment 8 whole-summary model, which never saw the real-error articles | does the start's overlap with 74 real-error articles matter? |
| `nli_start`, `nli_start_two_row` | start from a Hebrew NLI model on the same encoder (`ronke21/hebnli-neodictabert`, entailment = class 0, the other two classes together = not supported); it never saw the benchmark or injected data | is source dependence only word matching? does a start without injected data do better? |
| `fam_*`, `nli_fam_*` | 400 four-row + 500 two-row items with only generic edits (names, numbers, negation), only Hebrew-specific edits, or half each; from the released verifier and from the NLI start | does the Hebrew-specific data matter? |
| `four_row_fluent` | the edited evidence repaired for grammar by Qwen3-8B (1,186 of 4,256 passages passed the checks) | does word replacement leave broken grammar that the model learns from? |
| `evidence_only` | a classifier of the evidence against its edited copy, with no sentence | does the edit leave a trace in the evidence? |
| `real_pairs`, `real_sent`, `real_both`, `clean_cj_real_pairs` | real errors of 4 folds added to training; scored on the 5th | does training on real errors help? |
| `base_*`, `qwen_zero` | HEntailment, HebNLI, mDeBERTa-XNLI and Qwen3-8B as they are, same input | is the gain only from the short input? |
| `qwen_four_row` | four-row training of LoRA adapters on Qwen3-8B | does a large LLM learn more? |
| `retrieval` | dense (BGE-M3), hybrid and oracle evidence for the real pairs | is retrieval the bottleneck? |

Tests scored at the end of every run: held-out two-sources test (123 items: 62 generic, 38 Hebrew-specific), 92 real
error pairs, 5,531 real summary sentences, 200 one-wrong-word edits, the summary-level test, and (from 0dea559) the
**role-swap test** (48 hand-written items: both passages hold the same words, only who-did-what differs, so word
matching cannot solve it) and the **real two-sources test** (15 real pairs whose evidence can be edited to state the error).

## Configuration

### Models (configs in `model_configs/`; no weights are kept or committed)

| Model | Architecture | Size | Use |
|---|---|---|---|
| Released verifier `NLI-hebrew-binary-correctness-metric` | NeoBERT (`dicta-il/neodictabert`) for sequence classification: 28 layers, hidden 768, 12 heads, FFN 3,072, vocabulary 128,000, 2 classes (class 1 = faithful) | 0.36B | start of most arms |
| `verifier_CJ_seed42` (experiment 8) | same | 0.36B | start of clean_cj* |
| `ronke21/hebnli-neodictabert` | same encoder, 3 NLI classes (0 entailment, 1 contradiction, 2 neutral) | 0.36B | start of nli_*; also the HebNLI baseline |
| Qwen3-8B | decoder, 36 layers, hidden 4,096, 32 query / 8 key-value heads, FFN 12,288, bf16 | 8.2B | qwen_zero, qwen_four_row (LoRA r 16, alpha 32, dropout 0.05 on all attention and MLP projections), fluent repairs |

### Training (`../../train.py`, started by `../../gpu_server/run.sh <arm> <seed or fold>`)

| | |
|---|---|
| Input | evidence (3 article sentences, character 2-5-gram TF-IDF cosine, in article order) + sentence, max 512 tokens (Qwen: evidence cut at 3,000 characters, Hebrew yes/no prompt, score = logit of "כן" against "לא") |
| Optimiser | AdamW, learning rate 1e-5 (Qwen 5e-5), weight decay 0.01, warm-up 200 steps, linear decay to 10% |
| Loss | cross-entropy on every row + margin 2 on the logit difference within each evidence passage; every 4th step the faithful sentence with another item's evidence as an unsupported row |
| Steps | 3,000 items (seed arms), 4,760 (two_row_matched), 4,000 (fold arms), 7,500 (four_row_long); one item per step; the model after the last step is evaluated |
| Seeds and folds | 42, 13, 7; article-level folds (`real_folds.csv`) |
| Environment | shared conda env: Python 3.10.16, torch 2.6.0+cu124, transformers 4.49.0; Qwen arms: venv on the same Python with transformers 4.56.2, peft 0.21.3, accelerate 1.4.0 (`ENVIRONMENT.txt`) |
| Hardware | RTX 6000 Ada 48 GB (2-3 runs share one GPU), RTX 4090 24 GB, RTX 2080 Ti 11 GB (with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, peak 9.7 GB) |
| Time per run | encoder 11-22 min (shared RTX 6000), 8 min (4090), 12 min (2080 Ti); qwen_zero 17 min; fluent generation 148 min; four_row_fluent 7 min on a free RTX 6000 |

### Data

Built with `./run.sh prepare`; the CSVs hold article text and are not committed. MD5 checksums and row counts:
`DATA_CHECKSUMS.txt`. `evq_train.csv` 9,947 injected sentence pairs (4,256 allow the four rows; 515 articles, none of a
real error); `evq_validation.csv` 1,026; `evq_real_pairs.csv` 92; `real_folds.csv` 207; `real_sent_test.csv` 5,531;
`faithful_sent_test.csv` 1,962; `single_edit_test.csv` 200; `real_pairs_articles.csv` 92; `role_swap_test.csv` 48;
`real_four_row_test.csv` 15; `evq_train_fluent.csv` 9,947 (1,186 repaired passages). `fluent_sample_to_read.csv` (40
repairs for a Hebrew reader) is on the server and not committed (article text).

## Results

The full tables, written by the experiment's own scripts on the runs in `runs/`: `RESULTS_TABLES.md`
(`aggregate_arms.py`: all measures, the one-wrong-word, role-swap and real two-sources tables), `SUMMARY_LEVEL.md`,
`SCOPE.md` (real pairs by kind of error, with 95% intervals, and model combinations), `RETRIEVAL.md`, `SPEED.md`.
Values below are means over the 3 seeds (or the 5 out-of-fold folds) unless marked.

### 1. Main table

| Arm | Two sources | Hebrew-specific | Role swap | Real pairs AUC | Real two-sources (15) | One wrong word |
|---|---|---|---|---|---|---|
| Released verifier before training | 0.71 | 0.59 | 0.42 (Mac) | 0.53 | 0.59 (Mac) | |
| HEntailment / HebNLI / mDeBERTa-XNLI | 0.61 / 0.63 / 0.58 | | 0.51 / 0.99 / 0.89 | 0.51 / 0.53 / 0.53 | 0.55 / 0.56 / 0.54 | 0.54 / 0.57 / 0.55 |
| Qwen3-8B as it is | 0.74 | 0.65 | 1.00 | 0.62 | 0.69 | 0.65 |
| **four_row** | 0.89-0.92 | 0.86 | 0.68 | 0.61 | 0.68 | 0.83 |
| two_row | 0.83-0.84 | 0.76 | 0.61 | 0.61 | 0.64 | 0.86 |
| two_row_matched | 0.83 | 0.76 | 0.60 | 0.61 | 0.64 | 0.86 |
| two_row_ce | 0.82-0.85 | 0.76 | 0.62 | 0.62 | 0.68 | 0.82 |
| no_margin | 0.88-0.90 | 0.85 | 0.66 | 0.59 | 0.69 | 0.81 |
| no_unrelated | 0.88-0.91 | 0.86 | 0.66 | 0.61 | 0.67 | 0.82 |
| four_row_long (1 seed) | 0.93 | 0.93 | -- | 0.64 | -- | 0.84 |
| four_row_fluent | 0.89-0.90 | 0.84 | 0.68 | 0.60 | 0.69 | 0.82 |
| clean_cj | 0.89-0.91 | 0.84 | 0.69 | 0.63 | 0.70 | 0.83 |
| **nli_start** | 0.91 | 0.85 | **0.99** | **0.64** | 0.69 | 0.84 |
| nli_start_two_row | 0.84-0.86 | 0.77 | 0.98 | 0.64 | 0.65 | 0.86 |
| fam_generic / fam_hebrew / fam_both | 0.80 / 0.87 / 0.89 | **0.64 / 0.89** / 0.85 | -- | 0.55 / 0.61 / 0.61 | -- | 0.66 / 0.82 / 0.79 |
| nli_fam_generic / nli_fam_hebrew / nli_fam_both | 0.79 / 0.87 / 0.89 | **0.61 / 0.87** / 0.82 | 0.99 / 0.99 / 0.99 | 0.58 / 0.61 / 0.63 | 0.61 / 0.70 / 0.69 | 0.65 / 0.84 / 0.82 |
| real_pairs (3 seeds × 5 folds), out-of-fold | 0.90-0.92 | 0.86-0.87 | -- | 0.60-0.61 | -- | 0.82-0.83 |
| real_sent / real_both / clean_cj_real_pairs, out-of-fold | 0.89-0.91 | 0.83-0.85 | -- / 0.74 / 0.71 (folds run after 0dea559) | 0.59 / 0.62 / 0.61 | -- / 0.73 / 0.81 (training folds included) | 0.81-0.83 |
| evidence_only (1 seed; a probe, not a verifier) | 0.63 | 0.59 | -- | 0.57 | -- | 0.69 |
| qwen_four_row, partial (seed 7 step 2,000; seed 13 step 1,000) | 0.886 / 0.871 | 0.799 / 0.773 | -- | **0.651 / 0.669** | -- | -- |

"--": the run finished before the test existed (role swap and real two-sources were added at 0dea559; the four_row,
two_row and clean_cj runs were rerun for them, their earlier outputs are in `superseded_8bd21ac/`). Released-verifier
role-swap and real two-sources values are from the author's Mac run (`../../gpu_server/README.md`).

### 2. Real pairs by kind of error (`SCOPE.md`; AUC with 95% interval)

| Arm | all (92) | clear factual (32) | clear factual, covered by the evidence (24) | language form, declared family (16) | other, weak or arguable (35) |
|---|---|---|---|---|---|
| four_row | 0.61 [0.56, 0.66] | 0.69 [0.59, 0.80] | 0.75 [0.63, 0.86] | 0.64 [0.52, 0.77] | 0.52 [0.48, 0.57] |
| clean_cj | 0.63 [0.58, 0.68] | 0.73 [0.63, 0.84] | 0.79 [0.66, 0.89] | 0.57 [0.47, 0.67] | 0.54 [0.50, 0.59] |
| nli_start | 0.64 [0.59, 0.70] | 0.76 [0.66, 0.86] | 0.83 [0.72, 0.93] | 0.65 [0.57, 0.77] | 0.54 [0.47, 0.61] |
| four_row_long (1) | 0.64 [0.58, 0.69] | 0.75 [0.66, 0.85] | 0.81 [0.71, 0.92] | 0.64 [0.55, 0.76] | 0.55 [0.49, 0.61] |
| fam_generic | 0.55 [0.52, 0.59] | 0.62 [0.55, 0.71] | 0.66 [0.57, 0.76] | 0.51 [0.44, 0.58] | 0.50 [0.47, 0.53] |
| Qwen3-8B as it is | 0.62 [0.58, 0.66] | 0.72 [0.65, 0.81] | 0.75 [0.67, 0.87] | 0.58 [0.49, 0.71] | 0.58 [0.51, 0.67] |
| nli_start + nli_start_two_row (rank average) | 0.65 [0.59, 0.71] | 0.78 [0.68, 0.88] | 0.85 [0.74, 0.94] | 0.68 [0.58, 0.82] | 0.55 [0.49, 0.63] |

The kinds are the authors' one reading of the 88 errors (`../../results/real_pair_reading.json`), made before these
runs and not checked by anyone else, so this is an analysis of where the signal is, not a separate test set.

### 3. Retrieval (`RETRIEVAL.md`; four_row_keep seed 42 and the released verifier on sentence input, 92 pairs)

| Evidence | Corrected words in the evidence | four_row_keep AUC | Released verifier AUC |
|---|---|---|---|
| character TF-IDF (the paper's) | 58% | 0.61 | 0.53 |
| dense (BGE-M3) | 55% | 0.63 | 0.54 |
| hybrid | 57% | 0.63 | 0.54 |
| oracle (evidence of the corrected sentence, holding a corrected word when the article has one) | 72% | 0.63 | 0.54 |

### 4. Summary level (`SUMMARY_LEVEL.md`; 294 real LLM summaries against 201 human reference summaries)

Flagged at 5% false alarms: 7.5-24.1% over all arms and seeds (four_row 12.6-14.6%, two_row 15.3-18.4%, clean_cj
12.2-17.3%, nli_start 12.6-15.3%); summary AUC 0.55-0.66; the lowest sentence holds the recorded error in 20-30% of the
summaries (chance 12.9%).

### 5. Cost (`SPEED.md`; 400 real sentences, RTX 6000 Ada alone)

| Model | Batch 1 | Batch 16 | Peak memory |
|---|---|---|---|
| Encoder (0.36B) | 57.3 sentences/s | 156.1 sentences/s | 1.4 / 1.8 GB |
| Qwen3-8B | 20.2 sentences/s | 14.3 sentences/s | 15.8 / 24.3 GB |

### 6. Controls

- **Evidence alone** (sentence replaced by "-"): 0.50-0.60 in every verifier. The trained probe `evidence_only` does
  find a trace of the edit: AUC 0.74 (names, numbers, negation 0.80; Hebrew-specific 0.65). The two-sources test is
  balanced (each passage appears once as supported and once as not), so recognising the edited passage cannot by
  itself solve it; still, the edit is recognisable, mostly for swapped names and numbers.
- **Grammar of the edited evidence:** repairing it (`four_row_fluent`) changes nothing (0.89-0.90 against 0.89-0.92),
  so the model does not rely on broken agreement. The repairs were not checked by a Hebrew reader.
- **Class order** of every start checkpoint was printed and checked (0f3b0f7); every run starts above 0.45 on the injected pairs.
- **Reproducibility:** the same four_row configuration on two GPUs gives 0.903 and 0.918 (two sources) and 0.611 and
  0.622 (real pairs), about the seed spread.

## Conclusions

1. **Four-row training teaches source dependence on controlled tests.** Two-sources AUC 0.89-0.92 against 0.71 before
   training, 0.82-0.86 for every two-row variant (also with as many rows), 0.74 for Qwen3-8B as it is and 0.58-0.63 for
   NLI models. Longer training raises it to 0.93 (Hebrew-specific 0.93; one seed). The margin and unrelated rows add little.
2. **The Hebrew-specific injected data is what teaches Hebrew-specific errors, from either start.** Generic-only
   training: 0.64 (released start) and 0.61 (NLI start) on Hebrew-specific items, 0.65-0.66 on one wrong word.
   Hebrew-specific training: 0.89 and 0.87, 0.82-0.84. Generic-only is also the weakest on real errors (0.55 and 0.58).
3. **The NLI start is the best encoder start.** It solves the role-swap test (0.99, against 0.68 for four_row from the
   released verifier, whose start scores 0.42), so its source dependence is not word matching; it is also the best
   encoder on the real pairs (0.64; clear factual errors 0.76, those covered by the evidence 0.83). The role-swap gain
   comes from the NLI start itself (HebNLI alone 0.99), not from the four rows (nli_start_two_row 0.98).
4. **The start checkpoint's overlap with real-error articles is not a problem:** clean_cj matches four_row everywhere.
5. **On real errors the encoders stay at 0.59-0.64.** Neither the four rows (four_row 0.61, two_row 0.61), nor training
   on real pairs or sentences (0.59-0.62 out-of-fold), nor better or even oracle evidence (0.63), moves them. Qwen3-8B as
   it is reaches 0.62. The signal is in clear factual errors (0.69-0.83); weak or arguable errors stay near 0.5.
6. **The only arm above 0.65 on real errors is the partly trained Qwen3-8B** (0.65 at step 2,000 for seed 7, 0.67 at
   step 1,000 for seed 13, against 0.61 at step 0), with two-sources 0.87-0.89. These runs did not finish (out of memory),
   so this is a lead, not a result: `qwen_four_row` needs gradient checkpointing or a shorter evidence limit in
   `train.py` before it can complete.
7. **Absolute detection is low:** at 5% false alarms on whole summaries, 7.5-24% of the real erroneous summaries are flagged.
8. **Cost:** the encoder is 3 times faster than Qwen3-8B at batch 1 and 11 times faster at batch 16, with 13 times less memory.

For the paper: points 1-4 support the design, the Hebrew-specific error families and the evaluation on controlled
tests; point 5 must be reported as it is (no variant of the encoder improves real-error detection over simple training,
and a zero-shot LLM matches it); point 6 is the one open lead.

## Known issues (reported, not changed in the code)

- `qwen_zero` (EVAL_ONLY): `train.py` leaves every Qwen weight trainable and casts them to float32 (~33 GB). It ran on a
  free GPU. Freezing the weights when EVAL_ONLY is set would fix it.
- `qwen_four_row`: out of memory on a whole RTX 6000 Ada (47.4 GB) between step 0 and step 2,300 (5, 24 and 34 minutes in), with
  `expandable_segments`; the 20-step smoke test passed. Long evidence (up to 3,000 characters) in four rows plus an
  unrelated row, without gradient checkpointing, exceeds 48 GB. Logs and partial scores: `failed_runs/`.
- Two runs (evidence_only, nli_fam_both seed 42) ended with rc=1 because `rm -rf` of the model folder failed on NFS
  after training and evaluation had finished; the folder was removed and `done` written by hand (notes in `logs/Q2.steps.log`, `logs/Q3.steps.log`).
- Runs before 0dea559 lack the role-swap and real two-sources tests; four_row_long and the 15 real_pairs runs were not rerun for them.

## Files

| Path | What |
|---|---|
| `RESULTS_TABLES.md`, `SUMMARY_LEVEL.md`, `SCOPE.md`, `RETRIEVAL.md`, `SPEED.md` | the experiment's own tables on `runs/` (`RETRIEVAL_before_490c4d0.md`: the first retrieval run, without the oracle row) |
| `runs/<run>/` | `log.jsonl` (every evaluation with all measures), `console.log`, and the score CSVs: `real_scores`, `real_same_evidence`, `real_sent_all` / `real_sent_heldout`, `faithful_sent`, `single_edit`, `role_swap`, `real_four_row` (`*_step<N>.csv`); `done` is the marker the scripts need |
| `failed_runs/qwen_four_row_seed*` | logs and partial scores of the Qwen runs that ran out of memory |
| `superseded_8bd21ac/` | four_row, two_row, clean_cj and baselines before the reruns for the new tests |
| `superseded_baselines_3ce6c74/` | the first baseline run |
| `qwen_smoke/` | the Qwen smoke test beside another run (out of memory) and on a whole GPU (passed) |
| `smoke_20_steps_14h41/` | the first 20-step smoke test on the server |
| `model_configs/` | config.json of the released verifier, the clean_cj start, the NLI start, a trained four_row model and Qwen3-8B |
| `DATA_CHECKSUMS.txt`, `CODE_COMMIT.txt`, `ENVIRONMENT.txt` | data checksums and row counts; code commit; library versions |
| `logs/`, `runner/` | server queue logs and scripts (M*: arms; N: real-error folds; O: extra seeds, retrieval; Q, Q2, Q3: 2080 Ti; F: fluent; QS, QS2, QT: Qwen). Private names replaced by placeholders |

To reproduce: `cd gpu_server && RELEASED=<released verifier> CLEAN=<verifier_CJ_seed42> ./run.sh prepare && ./run.sh queue all`;
Qwen arms with `PYTHON=<python with transformers>=4.51 and peft>`.
