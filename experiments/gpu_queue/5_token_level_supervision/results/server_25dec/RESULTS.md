# Experiment 5, token-level supervision: GPU server results of 25 Dec

Both arms (TK, TKPW) with seed 42 after the full-length rehearsal passed, plus the full evaluation of the second design.

## Setup

| Item | Value |
|---|---|
| Start checkpoint | the released verifier `NLI-hebrew-binary-correctness-metric` (NeoDictaBERT encoder) |
| Algorithm | `pairwise_margin_run.py` with a token head (`token_head.pt`) that marks the edited tokens. TK: token loss + cross-entropy. TKPW: token loss + pairwise margin (copy below its original) + cross-entropy |
| Data | dataset 6 (`6_verifier_retrain_balanced_errors`), 4,000 pairs, held-out selection on `validation_pairs.csv` (100 pairs per number of errors) |
| Hyperparameters | 3 epochs, learning rate 1e-5, max length 4096, gate step 400, evaluation every 1,000 steps, seed 42 |
| Rehearsal | `PAIRS=8 EPOCHS=1 PW_HELD=2 PW_GATE_STEP=99` on the same GPU, passed (`training_logs/smoke_full_length_rehearsal/`) |
| Evaluation | `verifier_retrain_sparse_errors/evaluate/run_evaluation.sh TK`: held-out articles (1-4 errors), benchmark, K-edit curve, two-source test, article dependence, real erroneous summaries |
| Hardware and time | RTX 4090 24 GB; 158 min (TK) and 157 min (TKPW) of training, 21 min of evaluation |

## Results (`tables/retrain_v2_summary.md`, `tables/acceptance_summary.md`)

Held-out articles, copy scored below its own original by more than 0.05 (95% interval over articles):

| Group | released | TK | TKPW |
|---|---|---|---|
| all without inserted negation (rule 2 of the README) | 0.247 [0.177, 0.317] | 0.587 [0.486, 0.687] | **0.718 [0.652, 0.776]** |
| one error, without negation | 0.122 | 0.513 | 0.619 |
| Hebrew-specific families | 0.093 | 0.490 | 0.610 |
| paired AUC, all | 0.799 | 0.902 | 0.909 |

Acceptance tests:

| Test | Target | released | TK | TKPW |
|---|---|---|---|---|
| Benchmark AUC, Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.998 / 0.996 | 0.998 / 0.995 |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | **0.659 pass** | **0.577 pass** |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.649 fail | 0.640 fail |
| Injected AUC with the wrong article | near 0.5 | 0.960 | 0.786 | 0.822 |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 pass | 0.235 fail | 0.163 fail |
| 88 real pairs: erroneous below its correction (any margin; 0.5 = chance) | | | 0.466 | 0.602 |
| 88 real pairs: by more than 0.05 | | | 0.080 | 0.068 |
| Real erroneous summaries flagged at 0.5, all 333 | | 0.075 | 0.502 | 0.390 |

## Conclusions

1. **On synthetic errors in unseen articles, token supervision works:** TKPW nearly triples the share of copies
   ranked below their original without negation (0.718 against 0.247), and TK and TKPW are the only models of the
   second design that pass the one-edit test at 5% false alarms.
2. **The models use the article more than the released verifier** (wrong-article AUC 0.79-0.82 against 0.96), but
   not enough: the two-sources test stays far below its 0.75 target.
3. **No real-error gain is shown yet.** Real pairs are near chance (0.47 and 0.60 any margin, 7-8% by 0.05). The higher
   real-error flag rates at 0.5 come with 16-24% false alarms on faithful summaries, so by rule 1 of the README they
   must be read at a matched false-alarm rate. That scoring (`exp_real_errors_matched_fpr.py`) is running on the
   server and will be added in a follow-up commit.

## Evidence

| Claim | File |
|---|---|
| held-out and acceptance tables (they also list the earlier R0-R3 and B1 runs of the same evaluation) | `tables/` |
| per-item scores (ids and probabilities) | `scores/sparse_eval_*`, `scores/retrain_bench_*`, `scores/two_sources_*`, `scores/k_sensitivity_*`, `scores/acceptance_*.json` |
| training curves | `training_logs/`, `models/*/training_log.jsonl` |
| model configuration (weights and token heads stay on the server) | `models/*/config.json`, `models/*/FILES_ON_SERVER.txt` |
| run order, durations, exit codes, GPU use | `logs/queue_EX*`, `logs/queue_E6*`, `logs/queue_V5*`, `runner/` |
| code as run | `code/`, `CODE_COMMIT.txt` |
| data | `DATA_CHECKSUMS_AND_COLUMNS.txt` |
| software | `ENVIRONMENT.txt` |
