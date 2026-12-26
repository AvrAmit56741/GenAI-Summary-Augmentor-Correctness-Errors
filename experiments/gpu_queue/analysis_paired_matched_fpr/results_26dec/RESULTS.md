# Real errors at a matched false-alarm rate: paired bootstrap against the released verifier (26 Dec)

Rule 1 of every experiment README judges real errors at a matched false-alarm rate. The existing script
(`paper/results/eval/exp_real_errors_matched_fpr.py`) gives point values only. This analysis adds a confidence
interval for the question that matters: does a retrained model flag more of the 333 real erroneous summaries than the
released verifier at the same false-alarm rate?

## Method (`code/paired_matched_bootstrap.py`)

- The threshold of each model is the 1%, 5% or 10% quantile of its scores on the 639 faithful Injected summaries of the
  benchmark: the same definition as `exp_real_errors_matched_fpr.py` and experiment 9's `evaluate_real_cv.py`.
- Each of 2,000 bootstrap replicates resamples the 333 real erroneous summaries by article (207 articles) **and** the
  639 faithful summaries, recomputes every threshold, and takes the difference of flagged shares on the same items.
  The interval therefore includes the uncertainty of the threshold.
- Several seeds of one arm are pooled by averaging their differences inside each replicate; each seed alone is also
  reported. "Share <= 0" is the share of replicates in which the arm is not above released (a one-sided p-value).
- Inputs are the per-item score files already on the server; nothing was retrained or rescored. The point values
  match the existing tables exactly (for example exp 9 RP 0.351 / 0.351 / 0.402, released 0.183).
- The released verifier's 5% rate is 0.180 in the `matched` mode (benchmark scores from `scores.csv`) and 0.183 in
  experiment 9 (rescored by `evaluate_real_cv.py` at 4,096 tokens); each arm is compared with the released
  scores of its own evaluation.

Run on CPU (queue Z2, `logs/queue_Z2.steps_log.txt`), under a minute per file.

## Result at 5% false alarms (difference from released, 95% interval)

| Experiment | Arm | Seeds | Released | Arm | Difference | 95% interval | Share <= 0 |
|---|---|---|---|---|---|---|---|
| 9 | RP (real pairs only) | 3 | 0.183 | 0.368 | **+0.185** | **[+0.107, +0.260]** | 0.000 |
| 9 | RPI (real + injected pairs) | 3 | 0.183 | 0.310 | **+0.127** | **[+0.058, +0.203]** | 0.000 |
| 9 | INJ (injected pairs only, control) | 3 | 0.183 | 0.219 | +0.036 | [-0.025, +0.098] | 0.102 |
| 4 | PWF | 3 | 0.180 | 0.242 | +0.062 | [-0.004, +0.126] | 0.034 |
| 6 | CPWF | 1 | 0.180 | 0.222 | +0.042 | [-0.024, +0.136] | 0.093 |
| 8 | CJ (released recipe, clean data) | 3 | 0.180 | 0.152 | -0.028 | [-0.075, +0.041] | 0.685 |
| 7 | CI (Hebrew rows only) | 3 | 0.180 | 0.144 | -0.036 | [-0.078, +0.013] | 0.922 |
| 3 | B1 | 3 | 0.180 | 0.162 | -0.018 | [-0.076, +0.033] | 0.722 |
| 3 | B2 | 1 | 0.180 | 0.168 | -0.012 | [-0.080, +0.095] | 0.498 |
| 5 | TK | 1 | 0.180 | 0.168 | -0.012 | [-0.086, +0.095] | 0.519 |
| 5 | TKPW | 1 | 0.180 | 0.165 | -0.015 | [-0.089, +0.067] | 0.600 |
| 1 | R2 | 3 | 0.180 | 0.034 | -0.146 | [-0.199, -0.080] | 1.000 |
| 1 | R0 | 1 | 0.180 | 0.330 | +0.150 | [+0.074, +0.248] | 0.000 |

At 1% and 10% false alarms (full tables in the three `paired_matched_*.txt` files): RPI +0.047 [+0.006, +0.097] and
+0.210 [+0.139, +0.274]; RP +0.070 [+0.018, +0.113] and +0.251 [+0.185, +0.312]; PWF +0.018 [-0.037, +0.054] and
+0.060 [-0.017, +0.135].

## Conclusions

| Claim | Evidence |
|---|---|
| Training on the 88 real pairs (experiment 9) makes the verifier flag significantly more real erroneous summaries at the same false-alarm rate, at 1%, 5% and 10%, for RPI and RP, pooled and on every single seed. | `paired_matched_exp9.txt` |
| The gain is not from the training recipe alone: the same recipe with injected pairs only (INJ) is not significantly above released. | INJ rows |
| The pairwise margin with faithful replay (experiment 4, PWF) is above released on all three seeds, but the pooled interval just touches zero (one-sided p about 0.03 at 5%, not significant at 1% or 10%). It is supporting evidence, not a standalone result. | `paired_matched_exp4_exp6_exp7_exp8.txt` |
| Cross-entropy retraining on injected errors (B1, B2, CI, CJ) and token-level supervision (TK, TKPW, seed 42) do not change detection of real errors at a matched false-alarm rate. | same files |
| R0 (released data, new seed, experiment 1) is +0.150 on one seed although it is meant as the "same recipe, new seed" reference; it should be checked before any experiment-1 claim uses it. R2 is far below released. | `paired_matched_exp3_exp5_exp1.txt` |

## Files

`paired_matched_exp9.txt`, `paired_matched_exp4_exp6_exp7_exp8.txt`, `paired_matched_exp3_exp5_exp1.txt` (all
rows, all false-alarm levels, each seed alone), `code/paired_matched_bootstrap.py`, `logs/` and `runner/` (queue
Z2), `ENVIRONMENT.txt`. The per-item inputs are already in the repository: experiment 9 `scores_*.jsonl`, and
`real_errors_matched_fpr_*.csv` with `retrain_bench_*.jsonl` in each experiment's results folder.
