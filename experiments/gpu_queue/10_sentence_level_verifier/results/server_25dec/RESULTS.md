# Experiment 10, sentence-level verifier: GPU server results of 25 Dec

All 11 models of `run.sh` (SINJ once, SRPI and SRP for folds 0-4, seed 42) and the out-of-fold evaluation, both scorers.

## Setup

| Item | Value |
|---|---|
| Start checkpoint | the released verifier `NLI-hebrew-binary-correctness-metric` (NeoDictaBERT encoder, binary entailment head) |
| Algorithm | `pairwise_margin_run.py`: cross-entropy on the rows plus a pairwise margin loss (copy must score below its original), no token loss (`PW_PAIRWISE=1 PW_TOKEN=0`), no gate and no checkpoint selection: the model after the last step is evaluated |
| Training rows | `9_sentence_pairs/sent_train.csv` (pairs are single sentences); Natural rows, dense negatives and extra faithful rows stay whole summaries (from `train_B2.csv`) |
| Arms | SINJ: 600 injected sentence pairs, no real pair, one model for all folds. SRPI: 600 injected sentence pairs + the real sentence pairs of the four training folds x4. SRP: the real sentence pairs of the four training folds only, x8 |
| Hyperparameters | 2 epochs, learning rate 1e-5, max length 4096 tokens, 25 held pairs for selection logging, seed 42 |
| Evaluation | `9_train_on_real_errors/evaluate_real_cv.py`, every item scored by the model that did not train on its article; two scorers: `sentmin` (lowest sentence score of the summary) and `summary` (whole summary at once) |
| Hardware | RTX 4090 24 GB (and an L40S for the first SRPI fold-1 attempt, preempted) |
| Time | SRPI 24-25 min, SRP 15-16 min per fold; evaluation 264 min |

## Results (88 real pairs, 333 real erroneous summaries, intervals: bootstrap over articles)

Lowest-sentence scorer (`tables/real_cv_summary_sentmin.md`):

| Measure | released | SINJ | SRPI | SRP |
|---|---|---|---|---|
| erroneous below its correction by more than 0.05 | 0.034 | 0.034 | 0.023 | 0.023 |
| real errors flagged at 5% false alarms on faithful Injected | 0.267 [0.213, 0.326] | 0.222 | 0.264 | 0.294 [0.238, 0.352] |
| changed sentence alone: erroneous below corrected by more than 0.05 | 0.102 | 0.330 | 0.352 | 0.205 |
| changed sentence alone: corrected sentence flagged at 0.5 | 0.057 | 0.330 | 0.318 | 0.239 |
| faithful Injected summaries flagged at 0.5 (benchmark sanity) | 0.150 | 0.645 | 0.63-0.68 | 0.50-0.68 |

Whole-summary scorer (`tables/real_cv_summary.md`): erroneous below its correction by more than 0.05: 0.011 / 0.023 / 0.034 / 0.011;
real errors at 5% false alarms 0.183 / 0.138 / 0.186 / 0.213.

Paired difference from the released verifier on the pairs (more than 0.05): SINJ +0.000 [-0.046, +0.046], SRPI -0.011 [-0.063, +0.036], SRP -0.011 [-0.062, +0.040].

## Conclusions

1. **Negative.** Training on single changed sentences, with or without the real sentence pairs, does not rank real
   erroneous summaries below their corrections more often than the released verifier (all paired differences within +-0.05, intervals include 0).
2. At a matched 5% false-alarm rate no arm flags more real erroneous summaries than the released verifier beyond its interval (best: SRP 0.294 against 0.267).
3. The trained models do separate the changed sentence **in isolation** (0.33-0.35 against 0.10), but they also flag
   about a third of the corrected sentences, and the gain disappears once the sentence sits in its summary.
4. Training on sentences shifts the scale: 50-68% of faithful Injected summaries are flagged at 0.5 (released 15%),
   so threshold-0.5 rates (for example real errors flagged 0.72-0.78) are not evidence of better detection.

## Evidence

| Claim | File |
|---|---|
| all result tables | `tables/real_cv_summary*.md`, `tables/real_cv_results*.csv` |
| per-item scores (ids and probabilities only) | `scores/scores_*.jsonl` |
| training curves and final metrics | `training_logs/*.jsonl`, `training_logs/train_*_log.txt`, `models/*/all_results.json` |
| model configuration (weights stay on the server) | `models/*/config.json`, `models/*/FILES_ON_SERVER.txt` |
| run order, durations, exit codes, GPU use | `logs/queue_X2*`, `logs/queue_EX*`, `logs/queue_E5*`, `logs/queue_E6*`, `runner/` |
| the preempted L40S attempt and the stopped fold-2 run (not used) | `logs/preempted_or_stopped_partial_runs/` |
| code as run | `code/`, `CODE_COMMIT.txt` (run code unchanged between the start of the runs and this commit) |
| data | `DATA_CHECKSUMS_AND_COLUMNS.txt` (sha256, row counts and columns; the CSVs hold article text and are not in git) |
| software | `ENVIRONMENT.txt` |
