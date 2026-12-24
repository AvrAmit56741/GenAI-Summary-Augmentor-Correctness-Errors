# Experiment 2 results: generic vs Hebrew-specific vs both, pairwise design, seed 42 (server run, 24 Dec 2026)

Pairwise design of `../../README.md` ("Pairwise design"): the same pairwise-margin training from the released
verifier three times, differing only in which file the 2,000 sparse pairs come from. One seed (42) per arm; seeds 13
and 7 are not run yet.

| Arm | Pairs from | Kind of injected error |
|---|---|---|
| `PA1` | `train_A1_generic.csv` | generic families only |
| `PA2` | `train_A2_morph.csv` | Hebrew-specific families only |
| `PA3` | `train_A3_both.csv` | both |

## Main numbers

Held-out articles (`eval_balanced_heldout.csv`). Primary measure: share of pairs whose copy scores lower than its own
original by more than 0.05; 95% interval over articles in brackets.

| Test | Target | released | PA1 generic | PA2 Hebrew-specific | PA3 both |
|---|---|---|---|---|---|
| One error, Hebrew-specific families (259 pairs) | | 0.093 | 0.100 [0.069, 0.131] | **0.398** [0.315, 0.475] | 0.351 [0.287, 0.419] |
| Generic families, no negation (158) | | 0.171 | 0.506 [0.422, 0.594] | 0.310 [0.227, 0.390] | **0.544** [0.460, 0.637] |
| 1-4 errors without negation (673) | | 0.247 | 0.397 | 0.484 | **0.557** |
| One error without negation (417) | | 0.122 | 0.254 | 0.365 | **0.424** |
| Paired AUC, 1-4 errors | | 0.799 | 0.845 | 0.856 | **0.880** |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | 0.230 | 0.430 | 0.436 |
| Benchmark AUC Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.997 / 0.993 | 0.996 / 0.995 | 0.999 / 0.994 |
| False alarms on faithful Injected (threshold 0.5) | at most 0.05 | 0.005 | 0.033 | 0.052 (just over) | 0.038 |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.603 | 0.602 | 0.630 |
| Injected AUC, wrong article / no article | | 0.960 / 0.946 | 0.774 / 0.762 | 0.900 / 0.874 | 0.892 / 0.890 |
| Article alone explains of the score variance | | 0.263 | 0.200 | 0.226 | 0.175 |
| **Real erroneous flagged at 5% false alarms (333)** | | 18.0% | 17.4% | **25.5%** | **25.5%** |
| Same, articles not in the released training file (205) | | 19.5% | 20.0% | 28.8% | 27.8% |
| Real erroneous flagged at 10% false alarms | | 24.9% | 28.8% | **35.1%** | 32.4% |
| Real erroneous flagged at 5%, threshold on original references only | | 11.1% | 16.2% | 21.0% | 25.2% |
| 88 real pairs: erroneous scored below its correction (any margin) | 0.5 = chance | | 0.477 | 0.580 | 0.534 |

## Planned comparisons (bootstrap over articles, one seed each)

| Comparison | Group | Primary difference | 95% interval | Paired-AUC difference | 95% interval |
|---|---|---|---|---|---|
| PA2 minus PA1 | hebrew_specific | **+0.297** | [+0.219, +0.373] | +0.138 | [+0.096, +0.183] |
| PA2 minus PA1 | generic | -0.196 | [-0.288, -0.120] | -0.092 | [-0.143, -0.047] |
| PA2 minus PA1 | all_no_negation | +0.088 | [+0.017, +0.166] | +0.046 | [+0.008, +0.084] |
| PA3 minus PA1 | hebrew_specific | **+0.251** | [+0.194, +0.310] | +0.108 | [+0.073, +0.141] |
| PA3 minus PA1 | generic | +0.038 | [-0.007, +0.099] | -0.007 | [-0.056, +0.041] |
| PA3 minus PA1 | all_no_negation | +0.160 | [+0.108, +0.219] | +0.061 | [+0.027, +0.094] |
| PA3 minus PA2 | hebrew_specific | -0.046 | [-0.125, +0.047] | -0.030 | [-0.075, +0.009] |
| PA3 minus PA2 | generic | +0.234 | [+0.143, +0.347] | +0.085 | [+0.044, +0.132] |
| PA1 minus released | hebrew_specific | +0.008 | [-0.022, +0.039] | -0.008 | [-0.031, +0.009] |

All rows are in `tables/retrain_v2_summary.md`.

## Conclusions

1. **H1 holds: Hebrew-specific pairs teach Hebrew-specific errors, and generic pairs do not.** PA2 minus PA1 on
   Hebrew-specific one-error pairs is +0.297 [+0.219, +0.373]; PA1 is no better than the released verifier on them
   (+0.008 [-0.022, +0.039]). The effect is specific in both directions: PA2 is worse than PA1 on generic errors
   (-0.196). The morphology-aware supervision is isolated here with the same encoder, starting point, loss, number of
   pairs and steps.
2. **Both kinds together (PA3) keep both gains**: as good as PA2 on Hebrew-specific errors (-0.046, interval
   includes 0) and as good as PA1 on generic ones (+0.038, interval includes 0). It is best overall (no-negation
   0.557, paired AUC 0.880) and keeps false alarms under 5% (3.8%).
3. **Real errors follow the Hebrew-specific data**: at 5% false alarms PA1 (generic only) stays at the released level
   (17.4% vs 18.0%), while PA2 and PA3 reach 25.5%. With the threshold set on original references, PA3 is highest
   (25.2%). On the 88 real pairs, PA2 ranks the erroneous version below its correction most often (0.580).
4. Not solved by any arm: the one-edit test (0.43-0.44, target 0.50), two sources (0.60-0.63, target 0.75).
   PA2 has 5.2% false alarms at 0.5, just over the 5% target.
5. Limits: **one seed per arm**. The seed spread of comparable pairwise runs (experiment 9, RPI seeds 42/13/7:
   31.8 / 31.5 / 29.7%) is small next to the +0.30 Hebrew-specific difference, but seeds 13 and 7 are needed before
   the paper reports it as final. The known differences between the arms' data (source mix, summary length, edit
   size) are listed in `../../README.md`; the paired measure is used because they do not enter it.

## Configuration

| Setting | Value |
|---|---|
| Script | `../../run.sh pairwise <arm> 42` → `experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py` |
| Start | released verifier `NLI-hebrew-binary-correctness-metric` (neodictabert encoder) |
| Pairs | 2,000 (500 per number of errors 1-4), 3 epochs, 6,000 steps |
| Loss per step | cross-entropy on (A, S+) and (A, S-) + margin max(0, 2 - (z(A,S+) - z(A,S-))); cross-entropy on S+ under another pair's article (= unfaithful); one Natural row; one dense injected negative every fourth step; one faithful replay row (`PW_FAITHFUL=1`) |
| Optimiser | AdamW, learning rate 1e-5, weight decay 0.01, gradient accumulation 4, linear warm-up (10%) and decay |
| Max length | 4,096 tokens |
| Checkpoint | best held-out selection pairs (100 per k), evaluated every 1,000 steps; learning gate at step 400 (passed in all arms) |
| Evaluation | `./run.sh pairwise-evaluate` (shared `verifier_retrain_sparse_errors/evaluate/run_evaluation.sh PA`), then `paper/results/eval/exp_real_errors_matched_fpr.py` per model |
| Code | repository commit `ea11585` (branch `updatev1`) |
| Hardware | one RTX 6000 Ada (48 GB): PA2 99 min, PA1 110 min, PA3 104 min, evaluation 32 min |
| Environment | torch 2.6, transformers 4.49 |

## Data

`thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/`. The CSV files hold article text and are not in
git (`.gitignore`); they are rebuilt by `build_balanced_error_dataset.py` in that folder, whose `build_report.txt` is
in git. MD5 of the copies used on the server:

| File | MD5 |
|---|---|
| `train_A1_generic.csv` | `010244a8b443cebae943e53bb012fa91` |
| `train_A2_morph.csv` | `1943325a7f88a6e55ac3ddd1917e25a2` |
| `train_A3_both.csv` | `01747781699de4c03bfc19ae030855b0` |
| `train_B2.csv` (replay rows) | `0dce263f4963a05375f0bebe7d4c6c1a` |
| `validation_pairs.csv` | `5f312a7807cf0c3537bd93a0d9161f1a` |
| `eval_balanced_heldout.csv` | `ba7a177e0d126cfb5d17e14af2f5f06f` |

## Files

- `tables/`: acceptance and retrain_v2 summaries with bootstrap intervals and planned comparisons.
- `eval/`: per-item scores and reports (held-out pairs by family, benchmark, k-sensitivity, two sources, matched
  false-alarm test on real errors). IDs and probabilities only; two-sources files hold single edit words.
- `scores/`: cached scores read by the evaluation (also the released verifier's).
- `models/verifier_PA*_seed42/`: `all_results.json` (final selection metrics), `config.json`, `training_log.jsonl`.
  No weights (kept on the server).
- `training_logs/`: learning curves (held-out checks every 1,000 steps) and console logs.
- `logs/`: queue H step and console logs.
