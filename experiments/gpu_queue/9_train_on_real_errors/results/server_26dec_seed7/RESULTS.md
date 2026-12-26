# Experiment 9, training on real errors: INJ and RP seed 7 (third seed), GPU server, 26 Dec

Seeds 42 and 13 of all arms, and RPI seed 7, are in `../server_5folds/`. This folder adds the control `INJ` seed 7 and
the five fold models of `RP` seed 7, so every arm now has three seeds. `real_cv_summary.md` and `real_cv_results.csv`
here are the evaluation of all 33 models together (11 min, `logs/queue_W2.steps_log.txt`).

## Setup

| Item | Value |
|---|---|
| Start model | the released verifier, learning rate 1e-5, two epochs, pairwise margin with faithful replay (the `PWF` recipe of experiment 4), `code/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py` |
| Arms | `INJ`: 600 injected pairs, no real pair (one model for all folds). `RP`: the real pairs of four folds only, each 8 times (about 560), one model per fold. `RPI`: both |
| Data | `8_real_error_pairs/real_pairs.csv` (88 pairs: erroneous LLM summary and the same summary with one sentence corrected), `real_folds.csv` (5 folds by article), injected pairs and replay rows from `6_verifier_retrain_balanced_errors/train_B2.csv`. Checksums and columns: `DATA_CHECKSUMS_AND_COLUMNS.txt` |
| Evaluation | out of fold: every real pair and every one of the 333 real erroneous summaries is scored by a model that did not see its article; intervals by bootstrap over articles (`code/.../evaluate_real_cv.py`) |
| Hardware and time | RTX 4090 and RTX 6000: 18-20 min per model (`logs/queue_W*.steps_log.txt`) |

## Main results, three seeds (`real_cv_summary.md`)

| Measure | released | INJ s42 / s13 / s7 | RPI s42 / s13 / s7 | RP s42 / s13 / s7 |
|---|---|---|---|---|
| 333 real erroneous flagged at 5% false alarms | 0.183 [0.137, 0.236] | 0.258 / 0.198 / 0.201 | 0.318 / 0.315 / 0.297 | 0.351 / 0.351 / **0.402 [0.341, 0.468]** |
| same, articles outside the 88 pairs (204) | 0.162 | 0.250 / 0.201 / 0.196 | 0.324 / 0.304 / 0.289 | 0.348 / 0.353 / 0.373 |
| 333 flagged at 1% / 10% false alarms (seed 7) | 0.099 / 0.249 | 0.120 / 0.300 | 0.159 / 0.453 | 0.180 / 0.492 |
| 88 pairs: erroneous below its correction by > 0.05 | 0.011 | 0.080 / 0.114 / 0.068 | 0.023 / 0.068 / 0.080 | 0.034 / 0.045 / 0.034 |
| paired difference from released, same measure | - | +0.068 / +0.102 / +0.057 | +0.011 / +0.057 / +0.068 | +0.023 / +0.034 / +0.023 [-0.021, +0.069] |
| 88 pairs, the same with NO article | 0.000 | 0.000 / 0.011 / 0.000 | 0.000 / 0.000 / 0.000 | 0.045 / 0.034 / 0.023 |
| benchmark AUC Injected (per fold) | 0.995 | 0.997-0.999 | 0.996-0.999 | 0.978-0.990 |
| faithful Injected flagged at 0.5 (per fold) | 0.005 | 0.028-0.036 | 0.020-0.058 | 0.008-0.039 |

Summary-only control (n-gram classifier, no article): correction ranked above the erroneous summary in 0.477 of the
88 pairs (chance).

## Conclusions

| Claim | Evidence |
|---|---|
| Training on real pairs raises the share of the 333 real erroneous summaries flagged at a fixed 5% false-alarm rate, on every seed: RP 0.351-0.402 and RPI 0.297-0.318 against 0.183 for the released verifier. The bootstrap intervals of RP do not overlap with the released one. | `real_cv_summary.md`, row "flagged at 5% false alarms" |
| The gain is not only on the articles of the pairs: on the 204 summaries whose articles are not in any pair, RP flags 0.348-0.373 against 0.162. | row "without the articles of the pairs" |
| The gain beyond the injected-pair control comes from the real pairs: INJ alone reaches 0.198-0.258, below RPI and RP on every seed. | INJ columns |
| On the paired measure the picture is weaker: RP is not clearly above released (interval includes zero on seeds 42 and 7), and RP has a small gain with no article at all (0.023-0.045), which rule 2 of the README treats as a warning sign that part of what RP learned is the look of a correction. INJ and RPI keep the no-article value at 0. | rows "88 pairs" and "NO article" |
| RP lowers the benchmark AUC on Injected slightly (0.978-0.990, under the 0.98 target on two folds); RPI keeps it at 0.996-0.999. | benchmark table in `real_cv_summary.md` |

For the paper: with 88 real pairs, a verifier started from the released model detects clearly more real errors on
whole summaries of other models at a matched false-alarm rate, stable over three seeds. This supports "the limit is
the training data, not the model". RPI is the safer arm to report as the headline (no no-article gain, benchmark kept);
RP is the strongest on real errors.

## Files

`real_cv_summary.md`, `real_cv_results.csv`, `scores_*.jsonl` (per-item out-of-fold scores of every model, all seeds),
`models/` (configuration, results and file list of the six seed-7 models; weights stay on the server),
`training_logs/`, `logs/`, `runner/`, `code/`, `ENVIRONMENT.txt`, `CODE_COMMIT.txt`.
