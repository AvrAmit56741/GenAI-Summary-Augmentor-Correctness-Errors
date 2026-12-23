# Result format

Written by `../evaluate/run_evaluation.sh`. No retrained model has been evaluated yet.

The six training runs (R0–R3) finished on 23 Dec 2026: training metrics, curves, logs and test-split predictions
are in `training/README.md`.

**`acceptance_summary.md`**: the table to read first. One row per acceptance test, one column per run (mean over
seeds, range in parentheses), the released verifier first, with pass or fail where a target was fixed.

**`acceptance_results.csv`**: the same per run and seed.

| Column | Meaning | Script |
|---|---|---|
| `auc_injected`, `auc_natural` | benchmark AUC per part (1,889 and 2,135 pairs) | `exp_mfact_he.py` |
| `false_alarms_faithful` | share of the faithful Injected summaries with P(faithful) < 0.5 | same scores |
| `k1` | flagged with one one-word edit, 5% false alarms | `exp_k_sensitivity.py` |
| `two_sources_auc` | same summary, supporting vs. contradicting article | `exp_two_sources.py` |
| `wrong_article_auc`, `no_article_auc` | Injected AUC with another document's article, and with none (600 pairs) | `exp_acceptance_tests.py` |
| `real_all`, `real_newer` | share of the 333 (68) real erroneous summaries with P(faithful) < 0.5 | `exp_acceptance_tests.py` |
| `single_all`, `hebrew_specific`, `auc_single_all` | held-out sparse-error file, one corrupted claim | `exp_sparse_eval.py` |

**`retrain_summary.md`, `retrain_results.csv`**: the held-out sparse-error file in full (AUC and flagged rate per
group, intervals over articles, planned comparisons R2 vs R0, R2 vs released, R1 vs R0, R3 vs R0, R2 vs R1, R2 vs R3).
Same method and columns as `experiments/verifier_ablation_morph_vs_generic/results/README.md`.

**`scores/`**: row-level scores behind every number (`sparse_eval_retrain_<run>_seed<seed>.jsonl`,
`retrain_bench_<run>_seed<seed>.jsonl`, the K-edit and two-source summaries, `acceptance_retrain_<run>_seed<seed>.json`).

Released-model values in the first column are recomputed from the stored scores of the paper
(0.995 / 0.995, 0.179, 0.556, 0.960, 7.5%, 1.5%), so both columns come from the same scripts.

## Second design (23 Dec)

`run_evaluation.sh` now writes `retrain_v2_summary.md` and `retrain_v2_results.csv`: per run and seed, for the groups
k1, k2, k3, k4, all, hebrew_specific, generic, negation, the columns `pm_<group>` (primary: copy scored more than
0.05 below its own original), `pauc_<group>` (paired AUC), `auc_<group>` and `rate_<group>` (unpaired, secondary),
plus `injected_test_auc` and `article_share_of_variance`. The summary ends with the stage-1 verdict.
`acceptance_summary.md` shows the held-out rows with the paired measure. `results/training/` holds the first design's runs.
