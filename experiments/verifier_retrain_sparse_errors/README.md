# Experiment: retrain the verifier on sparse errors

Status (23 Dec 2026): all six runs trained; results in `results/training/README.md`. Acceptance tests not run yet.
Closes reviewer gaps A2, A3 and A4 in `docs/paper_gaps.md`.

## Why

The released verifier (`NLI-hebrew-binary-correctness-metric`, run of 4 Dec 2025) scores 0.995 AUC on the
benchmark but fails three checks:

| Check | Released model |
|---|---|
| Summaries with one injected edit that are flagged (5% false alarms) | 18% |
| Real erroneous LLM summaries flagged | 7.5% of 333 |
| Injected-part AUC when the article is replaced by a wrong one | 0.96 (it should fall to about 0.5) |

The cause we test: its training negatives carry a median of 7 error families each (2.9% have one), so the model
learned to detect a heavily edited summary and has little need to read the article.

## Hypothesis

Training on summaries with one, two or three errors, plus faithful summaries paired with the wrong article,
makes the verifier flag single errors and depend on the article, without losing benchmark accuracy.

## Data

No LLM generation. Every row is assembled from data already in `thesisdatasets/finetune_datasets/`:

| Source | Used for |
|---|---|
| `1_binary_verifier_RELEASED_041225/` (train, validation, test) | faithful rows, dense negatives, Natural part, test file |
| `2_article_level_detector_RELEASED_041225/` (single corrupted claims) | the one-, two- and three-error rows |
| benchmark `combined.csv` | leakage guard only |

Built files are in `thesisdatasets/finetune_datasets/4_verifier_retrain_sparse_errors/` (builder script,
`build_report.txt` and a README with construction details are there). The CSV files are git-ignored: copy them
to the server, or rebuild there with `python build_sparse_error_dataset.py` (seed 13, deterministic).

| File | Rows | Content |
|---|---|---|
| `train_R1.csv` | 21,125 | faithful 3,441; one error 4,229; two errors 972; three errors 983; dense 1,500; Natural 10,000 |
| `train_R2.csv` | 22,125 | R1 + 1,000 wrong-article rows |
| `train_R3.csv` | 17,670 | faithful 3,441; one error 4,229; Natural 10,000 |
| `validation_sparse.csv` | 2,758 | released validation 2,239 + 300 one-error, 60 two-error, 59 three-error, 100 wrong-article |

The test file is the released `test.csv` (2,918 rows) for every run, so test numbers compare directly with the
released model. No pair in any new file occurs in the test split or the benchmark.

## Runs

| Run | Train file | Validation file | Seeds | What it isolates |
|---|---|---|---|---|
| R0 | released `train.csv` | released `validation.csv` | 13 | seed noise of the released setup |
| R1 | `train_R1.csv` | `validation_sparse.csv` | 42 | sparse errors alone |
| R2 | `train_R2.csv` | `validation_sparse.csv` | 42, 13, 7 | the proposed model |
| R3 | `train_R3.csv` | `validation_sparse.csv` | 42 | one-error negatives only |

Six trainings, about 3 GPU hours each on the RTX 6000 Ada (estimate from the released run's size).

### More runs: baseline, ablation, generalization (added 22 Dec)

**22 Dec: the ablation runs (A1, A2, A3 and the two sensitivity runs) moved to their own folder, `experiments/verifier_ablation_morph_vs_generic/`, with their own run list, launcher and evaluation. Text about them below is kept for history; this folder's `runs.tsv` no longer lists them.**

Files in `thesisdatasets/finetune_datasets/5_verifier_ablation_generalization/` (its README has the details).

| Run | Priority | What it answers | Reviewer gap |
|---|---|---|---|
| M1 | 1 | Same encoder trained on the Natural rows alone | mFACT-He row |
| A1, A2, A3 | 2 | Generic errors only, Hebrew-specific only, both at the same budget | Morphological vs. generic ablation |
| S_Knesset, S_Weizmann, S_Wikipedia | 3 | Leave one source out | Generalization |
| F_construct_state_confusion, F_hebrew_root_pattern_confusion, F_sentence_negation | 3 | Leave one error family out | Generalization |
| S_Israel_Hayom, F_pronoun_reference_errors, F_verb_tense_swap | 4 | Further leave-one-out runs | Generalization |

In total 17 runs and 19 trainings (R2 has three seeds), about 57 GPU hours at three hours each: priority 1 is
7 trainings, priority 2 adds 3, priority 3 adds 6, priority 4 adds 3.

## Fine-tuning

`finetune/finetune_binary_verifier.py` is a copy of
`models_finetune/bertencoderclassifiers/binaryclassifiers/mfact_original_binary_classifier.py`, the script that
trained the released model, with three changes: `trust_remote_code=True` on the three model-loading calls (without it
the load stops at a y/N prompt and fails when not run interactively), and the line that printed the server address
is removed. Settings are those of the released run (`finetune/hyperparameters.args`): A third change (22 Dec): the script reads only the `premise`, `hypothesis` and `label` columns with pandas. Loading every column failed on the first real run (M1), because `doc_id` is numeric in one file and text in another; the 24-row dry run had not shown this. A fourth change (23 Dec): on an Apple GPU the script releases the allocator's cached blocks after every batch. Without it, a run on long articles of many different lengths slowed from 7 to 47 seconds per step within ten steps as the machine began to swap; with it the speed is steady. It does nothing on CUDA and does not change results.

| Setting | Value |
|---|---|
| Base model | `dicta-il/neodictabert` |
| Learning rate | 2e-5 |
| Batch size | 2, gradient accumulation 8 (effective 16) |
| Epochs | 1 |
| Max sequence length | 4,096 |
| Warmup steps | 500 |
| Weight decay | 0.01 |
| Max gradient norm | 1.0 |
| Evaluation and checkpoint | every 500 steps, keep 1 |
| Best checkpoint | highest `eval_f1` |
| Seed | per run (the released run used the default, 42) |

Run on the server, from `finetune/`:

```
export DATA_ROOT=/path/to/finetune_datasets     # holds the 1_… and 4_… folders
export OUT_ROOT=/path/to/output
./run_finetune.sh R2 42          # one run
./run_finetune.sh priority 1     # the 7 most important trainings
./run_finetune.sh all            # all 19
```

Finished runs are skipped, so the command can be restarted after an interruption. The launcher picks
`--eval_strategy` or `--evaluation_strategy` according to the installed transformers version.

**Dry run (22 Dec, local):** `R2 42` on 24 training rows ran end to end (train, evaluate, predict) and wrote the
model, `all_results.json`, `predictions.csv` and `training_info.txt`; `exp_sparse_eval.py` then scored the saved
model. To repeat it anywhere:

```
EXTRA_ARGS="--max_train_samples 24 --max_eval_samples 8 --max_predict_samples 8 --max_seq_length 256 --eval_steps 1 --save_steps 1 --warmup_steps 0 --gradient_accumulation_steps 1 --report_to none" ./run_finetune.sh R2 42
```

Each run writes `verifier_<run>_seed<seed>/` with the model, `all_results.json`, `predictions.csv`,
`training_info.txt` and `train.log`. Bring back the model folders (or push them to Hugging Face) for scoring.

### Running on the Mac (smoke-tested 22 Dec, Apple M5 Pro, 48 GB)

The released settings do not fit: padding every row to 4,096 tokens runs out of memory. This variant works:

```
EXTRA_ARGS="--pad_to_max_length False --per_device_train_batch_size 1 --gradient_accumulation_steps 16 --max_seq_length 3072 --report_to none" ./run_finetune.sh M1 42
```

Measured on 48-row tests: about 4.6 short (Natural) rows or 1 long (MAFAT) row per second; rows above about
3,100 tokens make the machine swap, hence the 3,072 cap. Estimated training time: M1 40 minutes, A1–A3 2.5 hours
each, R1–R3 4.5 hours each, plus evaluation passes. A model trained this way differs from the server settings in
batch size and maximum length and must be reported as such.

## Acceptance tests

Fixed before training. Scripts are in `paper/results/eval/`.

| Test | Released model | Target | Script |
|---|---|---|---|
| Benchmark AUC, each part | 0.995 | at least 0.98 | `analyze.py` |
| Flagged at one edit, 5% false alarms | 18% | at least 50% | `exp_k_sensitivity.py` |
| Same summary, two sources (AUC) | 0.556 | at least 0.75 | `exp_two_sources.py` |
| Injected AUC with the wrong article | 0.96 | near 0.5 | `exp_summary_only.py` |
| Real erroneous summaries flagged | 7.5% of 333 | reported, no target | `exp_real_errors_all_models.py` |
| False alarms on faithful rewrites | 0.5% | at most 5% | `exp_k_sensitivity.py` (gold rows) |
| One corrupted claim flagged, held-out articles, 5% false alarms | 44% (24% without negation; Hebrew-specific families 21%) | reported per family | `exp_sparse_eval.py` |

**One command** (added 23 Dec): put the model folder (it must contain `all_results.json`) under
`finetune/outputs/verifier_<run>_seed<seed>/`, then

```
cd evaluate && PYTHON=<python with torch> ./run_evaluation.sh        # all finished models
cd evaluate && PYTHON=<python with torch> ./run_evaluation.sh R2     # only R2
QUICK=1 ./run_evaluation.sh                                          # held-out file only
```

It runs every test of the table for each model, resumably, and writes `results/acceptance_summary.md` (released
model beside each run, pass or fail) and `results/retrain_summary.md`. Formats: `results/README.md`.
The wrong-article test uses the 600 Injected pairs of the paper's mismatch sample (released: 0.960; no article on
the same pairs: 0.946, against 0.950 on all 1,889). The real-summary test reads
`paper/results/eval/real_error_summaries.csv` (265 older + 68 newer; not in git, built from repo files by `build_real_error_summaries.py`, which the command runs when the file is missing).

The targets are proposals, not derived from data. R2 is reported as mean and range over its three seeds; a
difference from the released model counts only if it is larger than the R0 difference.

## Known limits

- The corrupted claims were never checked by a person; some one-error rows may not be factual errors.
- Faithful summaries are 28% of the MAFAT part in R2 (42% in the released file). If false alarms rise, add
  positives or reduce the one-error rows.
- Each reference summary appears in a median of 7 one-error rows that differ in one claim.
- The six error families that were never injected (agency reversal among them) are still absent.
- The released train file has 20 rows whose article is also in the test split or benchmark. R1–R3 drop them;
  R0 keeps them, as the released run did.

## Files

```
experiments/verifier_retrain_sparse_errors/
  README.md                         this file
  finetune/finetune_binary_verifier.py   training script (copy of the released one)
  finetune/hyperparameters.args     shared settings
  finetune/runs.tsv                 run -> train file, validation file, seeds
  finetune/run_finetune.sh          launcher
  evaluate/run_evaluation.sh        all acceptance tests for every finished model
  evaluate/collect_results.py       held-out sparse-error tables
  evaluate/acceptance_table.py      acceptance table
  results/README.md                 result format of the acceptance tests
  results/training/README.md        training results: per-model metrics, conclusions, caveats
  results/training/runs/            per-run metrics, training curves, logs, test predictions
thesisdatasets/finetune_datasets/4_verifier_retrain_sparse_errors/
  build_sparse_error_dataset.py     data builder
  build_report.txt                  counts and leakage checks
  README.md                         construction details
  *.csv                             built files (git-ignored)
```

## Results so far

### M1: mFACT-He baseline (22 Dec 2026) — done

| Item | Value |
|---|---|
| Purpose | the same encoder trained only on translated mFACT data; isolates the effect of the injected training data |
| Training file | `5_verifier_ablation_generalization/train_M1_mfact_only.csv`: 10,000 rows (5,000 faithful, 5,000 unfaithful), the Natural rows of the verifier's training data; 0 pairs in the benchmark or test split |
| Validation file | `validation_M1_mfact_only.csv`: 1,050 rows |
| Machine and settings | Apple M5 Pro (MPS); released hyperparameters with `--pad_to_max_length False` (the padded setting runs out of memory); batch 2 x accumulation 8; seed 42 |
| Training | 625 steps, 35 minutes, training loss 0.360; checkpoint kept: step 500 (the only evaluation step) |
| Validation | F1 0.960, accuracy 0.950 |
| Verifier's test split (2,918 pairs) | accuracy 0.691, F1 0.690 |

Benchmark (4,024 pairs; `paper/results/eval/exp_mfact_he.py`, same scoring as the verifier):

| Part | AUC | Balanced accuracy | Kendall tau-b | MorphEvalHeb AUC |
|---|---|---|---|---|
| Pooled | 0.880 [0.86, 0.90] | 0.779 | 0.531 | 0.992 |
| Injected (1,889) | 0.547 | 0.536 | | 0.995 |
| Natural (2,135) | 0.990 | 0.951 | | 0.995 |

Reading: translated mFACT supervision solves Natural and is near chance on Injected. It shows where the Injected
score comes from (the injected training data); it does not separate Hebrew-specific from generic injection (that is
the ablation, `../verifier_ablation_morph_vs_generic`) and does not show source-based verification (the
wrong-article test still gives 0.960 on Injected for the released verifier).

Limits: one seed; the 500-step warmup covers most of the 625 steps; not padded, unlike the released run.

Files: `logs/M1_seed42.train.txt`, `logs/M1_seed42.all_results.json`, `logs/M1_seed42.training_info.txt` (local
paths removed); row scores `paper/results/eval/mfact_he_M1.jsonl`; summary `paper/results/eval/mfact_he_M1.txt`.
The model itself (`finetune/outputs/verifier_M1_seed42/`) is on the Mac only, not in git.

### R0, R1, R2, R3 and the generalization runs — not run yet

### Warning for R0-R3 (23 Dec)

The ablation arms trained with this folder's settings failed (see
`experiments/verifier_ablation_morph_vs_generic/README.md`, "Failed first run"). The same settings apply here: R2 has
1,383 steps, so only steps 500 and 1,000 are evaluated, the last 383 steps are discarded, the warm-up is 500 steps,
and the checkpoint is chosen by F1 on a validation file dominated by Natural and dense-error rows. A returned R2
must pass the paired test (one-error copy scored below its own original) before any other number is read.

## Second design (23 Dec): one to four errors

The first design failed (results in `results/training/`; per-part analysis in `docs/paper_gaps.md` row 32): R2 and
R3 score faithful and erroneous Hebrew-article summaries the same. This section replaces the runs above.

| | First design | Second design |
|---|---|---|
| Errors per sparse negative | 68% one, 16% two, 16% three | 25% each: one, two, three, four |
| Epochs | 1 | 3 |
| Warm-up | 500 steps (36 to 50% of the run) | 10% of the steps |
| Evaluation and checkpoints | every 500 steps; the last steps were discarded | every 250 steps |
| Checkpoint chosen by | F1 on a file dominated by Natural and dense rows | paired AUC on one-to-four-error pairs (`eval_paired_auc`) |
| Primary measure | scores compared across articles | paired: each erroneous summary against its own original |
| Launch | all runs at once | one model, evaluated, then the rest; the launcher refuses the rest until stage 1 passes |

**Not validated yet:** that this recipe learns. The small learning tests (`experiments/verifier_ablation_morph_vs_generic/pilot/gate_can_it_learn.py`)
were still running when this was written; the settings (3 epochs, lr 2e-5) may change with their result. What is
tested: the data builder and its leakage checks, the training script with the paired metric and checkpoint choice
(4-step run on the Mac), and the result tables (on simulated scores).

### Runs (`finetune/runs_v2.tsv`, settings `finetune/hyperparameters_v2.args`)

| Stage | Run | Train file | Seeds | Starts when |
|---|---|---|---|---|
| 1 | B1 | `6_verifier_retrain_balanced_errors/train_B1.csv` | 42 | first |
| 2 | B1 | the same | 13, 7 | stage 1 passed |
| 3 | B2 | `train_B2.csv` (B1 + wrong-article rows) | 42 | stage 2 done |

```
cd finetune && PYTHON=<python> ./run_v2.sh B1 42            # stage 1, about 3,550 steps
cd ../evaluate && PYTHON=<python> QUICK=1 ./run_evaluation.sh   # verdict in results/retrain_v2_summary.md
cd ../finetune && ./run_v2.sh priority 2                    # refused until stage 1 passed
```

Time: three epochs over 8,941 long rows is about 2.2 times the long-row work of an R2 run (which took about
3 hours on an RTX 4090), so expect 6 to 7 hours per model. Not measured.

### Stage 1 pass criteria (fixed 23 Dec, before any run; provisional numbers)

All three, on `eval_balanced_heldout.csv`, computed by `evaluate/collect_results.py`:

1. **Not collapsed:** AUC on the Hebrew-article part of the released test split at least 0.95 (R2 had 0.54).
2. **Sees the error:** share of pairs in which the erroneous copy scores more than 0.05 below its own original is
   at least 0.10 higher than for the released verifier on the same pairs.
3. **Not article-only:** the article explains less than 90% of the score variance (the failed models: 100%).

If stage 1 fails, nothing else runs; the result is reported as it is.

### What the paper can claim from it

- B1 passes and beats the released verifier on 1-4 errors: the retraining request of the reviews is answered; then
  run the full acceptance tests (benchmark, two-source, real erroneous summaries).
- B1 fails: together with the first design, two recipes failed; reported as a negative result.

