# Experiment 3, balanced sparse-error retraining: all four runs on the GPU server, 25-26 Dec

Stage 1 (B1 seed 42) passed on 25 Dec (`../server_25dec_stage1/`). This folder holds the other three runs
(B1 seeds 13 and 7, B2 seed 42), the evaluation of all four together, and the matched false-alarm scoring of
B1 seed 42 that was promised in the stage-1 write-up.

## Setup

| Item | Value |
|---|---|
| Base model | `dicta-il/neodictabert` (encoder, trained from the base, not from the released verifier) |
| Algorithm | binary cross-entropy fine-tuning (`code/experiments/verifier_retrain_sparse_errors/finetune/finetune_binary_verifier.py`, launched by `run_v2.sh`); checkpoint chosen by paired AUC on `validation_pairs.csv` |
| Training data | `train_B1.csv`: 18,766 rows (10,000 Natural, 3,266 faithful, 1,500 dense negatives, 1,000 copies each with one, two, three and four errors). `train_B2.csv`: 19,766 rows, B1 plus 1,000 faithful summaries paired with a wrong article. Checksums and columns: `DATA_CHECKSUMS_AND_COLUMNS.txt` (the CSVs are not in git) |
| Hyperparameters (`code/.../hyperparameters_v2.args`) | 3 epochs, learning rate 2e-5, warm-up 10%, weight decay 0.01, batch 1 with gradient accumulation 16, max length 4096, evaluation and checkpoint every 250 steps, best checkpoint by `eval_paired_auc`, max grad norm 1.0 |
| Runs | B1 seed 13 (best checkpoint 3,000 of 3,516), B1 seed 7 (2,750 of 3,516), B2 seed 42 (3,500 of 3,705); per-checkpoint metrics in `models/*/checkpoint-*_trainer_state.json` |
| Hardware and time | two RTX 4090 24 GB: 133-142 min per training; the evaluation of all four models took 32 min (`logs/queue_Y2.steps_log.txt`) |
| Interruption | the first try of B1 seed 13 was stopped after 17 min when its Slurm job was preempted (25 Dec 23:33); its partial log is in `logs/preempted_partial_B1_seed13/`, and the run was restarted from the beginning |
| Environment | `ENVIRONMENT.txt`; code at the commit in `CODE_COMMIT.txt` |

## Acceptance tests (`tables/acceptance_results.csv`, per seed)

| Test | Target | released | B1 s42 | B1 s13 | B1 s7 | B2 s42 |
|---|---|---|---|---|---|---|
| Benchmark AUC, Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.997 / 0.995 | 0.998 / 0.996 | 0.997 / 0.995 | 0.997 / 0.996 |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | 0.417 | 0.397 | 0.338 | 0.392 |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.570 | 0.595 | 0.577 | 0.580 |
| Injected AUC with the wrong article | near 0.5 | 0.960 | 0.995 | 0.993 | 0.991 | **0.853** |
| Injected AUC with no article | reported | 0.946 | 0.994 | 0.938 | 0.972 | **0.697** |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 | 0.121 | 0.086 | 0.056 | 0.055 |
| Real erroneous summaries flagged at 0.5, all 333 | reported | 0.075 | 0.273 | 0.258 | 0.126 | 0.189 |
| 88 real pairs: erroneous below its correction by > 0.05 | reported | - | 0.068 | 0.011 | 0.023 | 0.045 |
| 88 real pairs: erroneous below its correction, any margin | 0.5 = chance | - | 0.602 | 0.545 | 0.500 | 0.523 |
| Held-out pairs, copy below its original by > 0.05 (1-4 errors) | above released | 0.514 | 0.727 | 0.733 | 0.672 | 0.708 |
| same, one error | reported | 0.332 | 0.584 | 0.584 | 0.516 | 0.539 |
| same, one error, Hebrew-specific families | reported | 0.093 | 0.386 | 0.375 | 0.313 | 0.324 |
| Paired AUC, 1-4 errors | reported | 0.799 | 0.860 | 0.870 | 0.851 | 0.858 |

## Real errors at a matched false-alarm rate (rule 1 of the README)

`eval/real_errors_matched_fpr_<model>.txt` (about 1 hour per model on CPU; B1 seed 42 on 25-26 Dec, queue Z1;
the other three on 26 Dec, queue Z2, `logs/queue_Z2.steps_log.txt`):

| Threshold set on | false alarms | released | B1 s42 | B1 s13 | B1 s7 | B2 s42 |
|---|---|---|---|---|---|---|
| all 639 faithful Injected summaries | 5% | 18.0% | **18.0%** | **18.3%** | **12.3%** | **16.8%** |
| original references only (209) | 5% | 11.1% | 12.0% | 9.9% | 7.2% | 13.2% |

Paired bootstrap of the difference from the released verifier at 5% false alarms (resampling articles and the faithful
summaries that set the threshold; `../../../analysis_paired_matched_fpr/results_26dec/paired_matched_exp3_exp5_exp1.txt`):
B1, mean of three seeds, -0.018 [-0.076, +0.033]; B2 -0.012 [-0.080, +0.095]. No model is different from the released verifier.

## Conclusions

| Claim | Evidence |
|---|---|
| Balanced sparse errors in cross-entropy training make held-out injected pairs easier: the copy is scored below its original much more often than by the released verifier, on all three B1 seeds (0.67-0.73 against 0.51; one error 0.52-0.58 against 0.33). | `tables/acceptance_results.csv`, rows `pm_all`, `pm_k1` |
| No run passes the one-edit test (0.34-0.42, target 0.50), the two-sources test (0.57-0.60, target 0.75) or the false-alarm test (0.055-0.121, target 0.05). | same file |
| The B1 models do not read the article: with the wrong article or with no article they still separate Injected summaries (AUC 0.94-0.99). | `wrong_article_auc`, `no_article_auc` |
| The 1,000 wrong-article faithful rows of B2 make the model more dependent on the article (wrong article 0.853, no article 0.697, against 0.99 for B1 seed 42), at no cost on the benchmark; it is still far from 0.5. One seed only. | B2 column |
| On the 333 real erroneous summaries, no model flags more than the released verifier at the same 5% false-alarm rate (B1 12.3-18.3%, B2 16.8%, released 18.0%; bootstrap intervals include zero). The higher share flagged at 0.5 (0.13-0.27) comes with more false alarms, not with better detection. | `eval/real_errors_matched_fpr_*.txt`, bootstrap file above |
| On the 88 real pairs no run is clearly above chance (any margin 0.50-0.60). | `real_pairs_*` columns |

The result for the paper: balanced sparse-error retraining improves the injected paired measure but does not make the
verifier detect more real errors at a fixed false-alarm rate, and B1 still ignores the article.

## Files

- `tables/`: acceptance and retraining tables of all models scored in this copy of the repository (also R0-R3 and TK/TKPW).
- `scores/`: per-item scores (`retrain_bench_*`, `sparse_eval_*`, `acceptance_*`, `two_sources_*`, `k_sensitivity_*`); test-split predictions without the text columns.
- `eval/`: matched false-alarm results and per-item evaluation files (CSV files without the text columns).
- `models/`: configuration, `all_results.json`, trainer states and the list of model files on the server. The weights are kept on the server, not in git.
- `training_logs/`, `logs/` (queue step logs, tmux output, GPU use every 30 s), `runner/` (queue scripts), `code/` (copies of the scripts that ran).
