# Experiment 3, balanced sparse-error retraining: stage 1 on the GPU server, 25 Dec

Stage 1 is one model, B1 seed 42; the other runs (B1 seeds 13 and 7, B2 seed 42) are refused until it passes. **It passed.**
The other three runs started on 25 Dec at 23:16 on two RTX 4090s and will be committed when they and their evaluation finish.

## Setup

| Item | Value |
|---|---|
| Base model | `dicta-il/neodictabert` (encoder, trained from the base, not from the released verifier) |
| Algorithm | binary cross-entropy fine-tuning (`finetune_binary_verifier.py`), checkpoint chosen by paired AUC on `validation_pairs.csv` |
| Training data | `6_verifier_retrain_balanced_errors/train_B1.csv` (18,766 rows; one to four errors in equal numbers, with dense and Natural rows; sparse negatives 21%) |
| Hyperparameters (`hyperparameters_v2.args`) | 3 epochs, learning rate 2e-5, warm-up 10%, weight decay 0.01, batch 1 with gradient accumulation 16, max length 4096, no padding to max length, evaluation and checkpoint every 250 steps, best checkpoint by `eval_paired_auc`, max grad norm 1.0, seed 42 |
| Hardware and time | RTX 4090 24 GB: 144 min for training and evaluation. It did not fit an RTX 2080 Ti (11 GB) even with 30 steps, and NeoBERT has no gradient checkpointing (`logs/memory_test_on_rtx2080_*`) |
| Data check | `validate_data.py` ended with `total FAIL lines: 0` before training (`tables/validate_data_report_before_stage1.txt`) |

## Stage-1 gate

| Criterion | Value | Verdict |
|---|---|---|
| (a) AUC on the Hebrew-article part of the released test split at least 0.95 | 0.997 | pass |
| (b) primary measure on pairs without inserted negation at least 0.10 above the released verifier (0.247) | 0.559 | pass |
| (c) article explains less than 90% of the score variance | 0.231 | pass |

## Acceptance tests (`tables/acceptance_summary.md`)

| Test | Target | released | B1 seed 42 |
|---|---|---|---|
| Benchmark AUC, Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.997 / 0.995 |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | 0.417 fail |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.570 fail |
| Injected AUC with the wrong article / with no article | near 0.5 / reported | 0.960 / 0.946 | 0.995 / 0.994 |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 | 0.121 fail |
| Held-out, copy below its original by more than 0.05, without negation | above released | 0.247 | 0.559 |
| 88 real pairs: erroneous below its correction (any margin) / by 0.05 | | | 0.602 / 0.068 |
| Real erroneous summaries flagged at 0.5 | | 0.075 | 0.273 |

## Conclusions

1. The gate passed, so the remaining runs are allowed by the design, and they are running.
2. B1 learns the synthetic sparse errors (0.559 against 0.247 without negation), but **it scores Injected summaries just as
   well with the wrong article or with no article** (AUC 0.995 and 0.994). On the Injected benchmark it reads the summary,
   not the article. Gate (c) measures something else (variance explained by the article) and does not catch this.
3. It fails the one-edit, two-sources and false-alarm tests, and real pairs stay near chance. The real-error rate at a
   matched false-alarm rate (rule 1) is being scored on the server and will come with the follow-up commit.
4. Experiment 5 (TK, TKPW, from the released verifier) is better than B1 on every synthetic measure in the same tables.

## Evidence

| Claim | File |
|---|---|
| gate verdict and tables | `tables/retrain_v2_summary.md`, `tables/acceptance_summary.md`, `tables/STAGE1_PASSED.txt` |
| per-item scores (ids and probabilities only; test predictions without the article and summary columns) | `scores/` |
| training log, trainer state; the model kept is the best checkpoint, step 2,250 of 3,516 (validation paired AUC 0.875) | `training_logs/B1_seed42_train_log.txt`, `models/verifier_B1_seed42/*` |
| model configuration (weights stay on the server) | `models/verifier_B1_seed42/config.json`, `FILES_ON_SERVER.txt` |
| run order, exit codes, GPU use | `logs/queue_F5*`, `logs/queue_T3*`, `runner/exp3_after.sh` |
| code and settings as run | `code/` (`hyperparameters_v2.args`, `runs_v2.tsv`, `run_finetune.sh`, `finetune_binary_verifier.py`, evaluation), `CODE_COMMIT.txt` |
| data | `DATA_CHECKSUMS_AND_COLUMNS.txt` |
| software | `ENVIRONMENT.txt` |
