# Experiment 1 results: the six first-design retrained verifiers (server run, 23-24 Dec 2026)

Models: R0 seed 13 (released data, new seed), R1 seed 42, R2 seeds 42, 13, 7, R3 seed 42. Trained earlier on the
server (`experiments/verifier_retrain_sparse_errors`, commit 93b2fd2); scored here with
`experiments/verifier_retrain_sparse_errors/evaluate/run_evaluation.sh` and `paper/results/eval/exp_real_errors_matched_fpr.py`.

## Main table

| Test | Target | released | R0 | R1 | R2 (3 seeds, range) | R3 |
|---|---|---|---|---|---|---|
| Benchmark AUC, Injected | >= 0.98 | 0.995 | 0.997 | 0.896 | 0.580 (0.568-0.603) | 0.581 |
| Benchmark AUC, Natural | >= 0.98 | 0.995 | 0.995 | 0.993 | 0.993 | 0.994 |
| One edit flagged at 5% false alarms | >= 0.50 | 0.179 | 0.221 | 0.121 | 0.333 (0.167-0.500) | 0.060 |
| Two sources AUC | >= 0.75 | 0.556 | 0.568 | 0.526 | 0.503 | 0.500 |
| False alarms on faithful Injected (0.5) | <= 0.05 | 0.005 | 0.008 | 0.574 | 0.981 (0.955-1.000) | 0.355 |
| Real erroneous flagged at 0.5 (333) | reported | 0.075 | 0.114 | 0.580 | 0.953 | 0.387 |
| Real erroneous flagged at 5% false alarms (threshold on faithful Injected) | reported | 0.180 | 0.330 | 0.057 | 0.034 (0.006-0.063) | 0.054 |
| Held-out one-error copy below its original by > 0.05 | above released | 0.332 | 0.392 | 0.327 | 0.002 | 0.000 |
| Paired AUC, 1-4 errors | reported | 0.799 | 0.840 | 0.720 | 0.508 | 0.506 |

## Conclusions

1. **The first-design retraining failed.** R2 (3 seeds) and R3 collapsed: they flag most faithful summaries and
   score an erroneous copy the same as its original (paired AUC about 0.51). R1 loses the Injected benchmark and
   has 57% false alarms. At a matched 5% false-alarm rate all of R1-R3 catch far fewer real errors than the
   released model (3-6% against 18%).
2. **R0 (released data, new seed) is as good as the released model** on every benchmark test, and catches 33% of
   real errors at 5% false alarms against 18%. Experiment 8 (three seeds of the same recipe, 14-17%) shows this
   is seed variation, not a better recipe.
3. For the paper: the objection "the retrained models were never evaluated" is closed with a negative result.

## Files

- `tables/`: `acceptance_summary.md` (the table above, full), `acceptance_results.csv`, `retrain_v2_summary.md`
  and `retrain_v2_results.csv` (held-out paired tests with intervals and planned comparisons).
- `scores/`: per-model raw scores (ids and probabilities only): `retrain_bench_*.jsonl` (benchmark),
  `sparse_eval_retrain_v2_*.jsonl` (held-out pairs), `acceptance_retrain_v2_*.json`, `k_sensitivity_summary_*`,
  `two_sources_summary_*`, `test_predictions_*.csv` (test split, text columns removed); `*_released_seed0*` is
  the released verifier on the same items.
- `eval/`: everything `paper/results/eval` wrote for these models, including `real_errors_matched_fpr_*.{txt,csv}`
  (real errors at matched false-alarm rates; the csv has one row per real summary with both models' scores).
- `logs/`: the queue's step log and console log.
- The same files are also in `experiments/verifier_retrain_sparse_errors/results/` and `paper/results/eval/`,
  where the evaluation scripts read them. Model metadata (no weights) is in
  `experiments/verifier_retrain_sparse_errors/outputs*` from commit 93b2fd2.
