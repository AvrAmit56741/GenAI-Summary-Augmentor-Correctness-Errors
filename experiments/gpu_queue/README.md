# GPU queue: the eight server experiments (written 23 Dec 2026)

Eight experiments that need a GPU, in the order of their value for the paper. Each folder has a README (goal, gap closed,
data, models, design, requirements, command, expected results, how to read the outcome) and a `run.sh`.

| # | Folder | Trains? | GPU time | Ready |
|---|---|---|---|---|
| 1 | `1_score_existing_models` | no | about 1 hour per model, 6 models | yes |
| 2 | `2_ablation_generic_vs_morph` | 9 runs | 3 to 4 hours each | yes |
| 3 | `3_retrain_balanced_errors` | 4 runs | about 4 hours each | yes |
| 4 | `4_pairwise_margin` | 3 runs | about 6 hours each | yes; start after the Mac pilot is read |
| 5 | `5_token_level_supervision` | 6 runs | about 6 hours each | yes; code smoke-tested on four pairs only |
| 6 | `6_from_scratch_pairwise_token` | 12 runs (4 arms, 3 seeds) | about 6 hours each | yes; rehearsed at tiny size; local learning gate in `VALIDATION.md` |
| 7 | `7_single_part_training` | 4 runs | about 5 hours each (Hebrew-article arm), 1 hour (translated arm) | yes; rehearsed at tiny size |
| 8 | `8_released_recipe_clean_seeds` | 3 runs | about 2.5 hours each | yes; rehearsed at tiny size |

Experiments 6 to 8 train from the base encoder and were added after the user confirmed that full retraining is
possible. 6 is the cleanest test of the paper's main claim (contrastive objective, three epochs, no released verifier
in the starting point, no evaluation article in the training data). 8 gives the headline numbers on clean data with
three seeds and is the control of 7, which tests whether joint training on the two data sources caused the verifier
to ignore the article on Injected. 7 and 8 share the launcher, settings and result tables in `released_recipe/`.
Experiment 4 has a new arm `PWF` (one more faithful summary per step), because its pilot raised false alarms.

Suggested order with several GPUs: experiment 1, stage 1 of experiment 3, `CJ` seed 42 (experiment 8) and `SPW` seed 42
(experiment 6) at once; then the rest of 8 and 7 (short runs), stage 1 of 2, and the other arms of 6, 4 and 5.

Experiment 1 and stage 1 of experiment 3 can start at once. Stage 1 of experiment 2 follows stage 1 of experiment 3.
Before anything: `python validate_data.py` must end with `total FAIL lines: 0` on the server's copy of the data. Every model is scored by the same evaluation
(`experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh`): held-out pairs with one to four errors,
the benchmark, the edit curve, the two-source test, article dependence and the 333 real erroneous summaries.

Not covered by that evaluation yet: the 88 corrected real-error pairs. `paper/results/eval/exp_judge_blindspot.py local`
scores them with the released verifier only.

After the runs, send back for each experiment the folder named under "What to send back" in its README.
