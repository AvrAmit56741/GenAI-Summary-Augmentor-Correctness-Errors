# GPU queue: the five server experiments (written 23 Dec 2026)

Five experiments that need a GPU, in the order of their value for the paper. Each folder has a README (goal, gap closed,
data, models, design, requirements, command, expected results, how to read the outcome) and a `run.sh`.

| # | Folder | Trains? | GPU time | Ready |
|---|---|---|---|---|
| 1 | `1_score_existing_models` | no | about 1 hour per model, 6 models | yes |
| 2 | `2_ablation_generic_vs_morph` | 9 runs | 3 to 4 hours each | yes |
| 3 | `3_retrain_balanced_errors` | 4 runs | about 4 hours each | yes |
| 4 | `4_pairwise_margin` | 3 runs | about 6 hours each | yes; start after the Mac pilot is read |
| 5 | `5_token_level_supervision` | 6 runs | about 6 hours each | yes; code smoke-tested on four pairs only |

Experiment 1 and stage 1 of experiment 3 can start at once. Stage 1 of experiment 2 follows stage 1 of experiment 3.
Before anything: `python validate_data.py` must end with `total FAIL lines: 0` on the server's copy of the data. Every model is scored by the same evaluation
(`experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh`): held-out pairs with one to four errors,
the benchmark, the edit curve, the two-source test, article dependence and the 333 real erroneous summaries.

Not covered by that evaluation yet: the 88 corrected real-error pairs. `paper/results/eval/exp_judge_blindspot.py local`
scores them with the released verifier only.

After the runs, send back for each experiment the folder named under "What to send back" in its README.
