# Experiment 8 results: released recipe on clean data, `CJ` seeds 42, 13, 7 (server run, 23-24 Dec 2026)

`CJ` = the released training recipe on the released data with the articles of the real-error set removed.
Seed 42 trained on an RTX 6000, seeds 13 and 7 on an RTX 4090. Evaluated with `./run.sh evaluate` (shared
evaluation folder `experiments/gpu_queue/released_recipe/results/`) and `exp_real_errors_matched_fpr.py`.

## Main table

| Test | Target | released | CJ 42 | CJ 13 | CJ 7 | CJ mean (range) |
|---|---|---|---|---|---|---|
| Test split accuracy / F1 | | 0.968 / 0.962 | 0.969 / 0.962 | see models/ | see models/ | |
| Benchmark AUC, Injected | >= 0.98 | 0.995 | 0.997 | | | 0.997 (0.996-0.998) |
| Benchmark AUC, Natural | >= 0.98 | 0.995 | 0.995 | | | 0.995 |
| One edit flagged at 5% false alarms | >= 0.50 | 0.179 | 0.229 | | | 0.214 (0.192-0.229) |
| Two sources AUC | >= 0.75 | 0.556 | 0.559 | | | 0.566 (0.559-0.579) |
| False alarms on faithful Injected (0.5) | <= 0.05 | 0.005 | 0.058 | 0.023 | 0.008 | 0.030 |
| Real erroneous flagged at 0.5 (333) | reported | 0.075 | 0.198 | 0.081 | 0.060 | 0.113 |
| Real erroneous flagged at 1% false alarms | reported | 0.099 | 0.090 | 0.054 | 0.066 | 0.070 |
| Real erroneous flagged at 5% false alarms | reported | 0.180 | 0.168 | 0.141 | 0.147 | 0.152 |
| Real erroneous flagged at 10% false alarms | reported | 0.249 | 0.285 | 0.318 | 0.291 | 0.298 |
| Held-out copy below its original by > 0.05, all | above released | 0.514 | | | | 0.554 (0.495-0.601) |
| Held-out, one error | | 0.332 | | | | 0.380 (0.324-0.427) |
| Held-out, Hebrew-specific families | | 0.093 | | | | 0.133 (0.081-0.208) |
| Paired AUC, 1-4 errors | | 0.799 | | | | 0.816 (0.793-0.833) |

Planned comparison, CJ (3 seeds) minus released, held-out primary measure: all +0.041 [+0.017, +0.064];
without negation +0.064 [+0.030, +0.100]; one error without negation +0.066 [+0.038, +0.095];
Hebrew-specific +0.040 [+0.009, +0.070] (95% intervals over articles; `tables/retrain_v2_summary.md`).

## Conclusions

1. **The benchmark is not an artefact of the leaked articles.** Without the real-error articles in training, all
   three seeds keep the benchmark (Injected 0.996-0.998, Natural 0.995) and the test split.
2. **No gain on real errors.** At matched false-alarm rates of 1% and 5% all three seeds catch slightly fewer real
   errors than the released model (5% rate: 14.1-16.8% against 18.0%); at 10% they catch more (28.5-31.8%
   against 24.9%). The thresholds sit very close to 1, so these numbers are sensitive.
3. **A small, consistent gain on injected one-error pairs** (+0.04 to +0.07, intervals above 0), still far from
   the 0.50 target at one edit.
4. **Seed spread:** real errors at 0.5 range 6-20% across seeds; R0 (experiment 1, released data, new seed)
   reached 33% at 5% false alarms. Single-seed real-error numbers should not be reported without this spread.

## Files

- `tables/`: shared summaries of `released_recipe/results` (also contain `CI`, `CN` of experiment 7).
- `scores/`, `eval/`: raw per-model scores and every `paper/results/eval` output for the three seeds (ids and
  probabilities; test predictions without text); `*_released_seed0*` = released verifier on the same items.
- `models/verifier_CJ_seed*/`: training metadata (results json, trainer state incl. checkpoint-1000, training
  args, config, test predictions without text). No weights.
- `logs/`: queue A (seed 42) and queue D (seeds 13, 7) step and console logs.
