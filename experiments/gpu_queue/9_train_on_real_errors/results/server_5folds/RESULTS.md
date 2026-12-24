# Experiment 9 results: training on real errors, all 5 folds (server run, 23-24 Dec 2026)

**Update 24 Dec 16:40: RPI seed 7 (third seed).** Real erroneous flagged at 5% false alarms 0.297 [0.243, 0.353]
(seeds 42 / 13 / 7: 0.318 / 0.315 / 0.297); articles outside the pairs 0.289; 10% false alarms 0.453; 1% 0.159.
Benchmark AUC Injected 0.996-0.999, Natural 0.995-0.997; faithful Injected flagged 0.034-0.058 (fold 4 just over 5%).
Erroneous below its correction by > 0.05: +0.068 [+0.011, +0.132] over released. **RPI is stable over three seeds
(29.7-31.8%, all far above the released 18.3%).**

**Update 24 Dec 13:36: RP seed 13.** Real erroneous flagged at 5% false alarms 0.351 [0.293, 0.409], identical to seed 42
(0.351); benchmark AUC Injected 0.982-0.990, Natural 0.995-0.996; faithful Injected flagged 0.008-0.039; erroneous below
its correction by > 0.05: +0.034 [+0.000, +0.077] over released. **RP is the best model on real errors on two seeds.**

**Update 24 Dec 11:40: second seed (13) for INJ and RPI.** Real erroneous flagged at 5% false alarms:
RPI seed 13 0.315 [0.259, 0.371] vs seed 42 0.318; INJ seed 13 0.198 [0.154, 0.247] vs seed 42 0.258.
Same, articles outside the pairs: RPI 0.304 / 0.324, INJ 0.201 / 0.250. 10% false alarms: RPI 0.456 / 0.468.
Paired difference from released (erroneous below its correction by > 0.05): INJ seed 13 +0.102 [+0.022, +0.193],
RPI seed 13 +0.057 [+0.010, +0.118]. Benchmark AUC Injected 0.997-0.999, Natural 0.995-0.996; faithful Injected
flagged 0.020-0.049. **The RPI gain repeats almost exactly; the INJ-only gain is smaller and seed-dependent**, so
the gain beyond INJ is attributable to the real pairs. RPI seed 7 is in the update at the top; all seeds are
in `real_cv_summary.md`.

Arms, seed 42: `INJ` (control: injected pairs only, one model), `RPI` (real pairs + injected, folds 0-4),
`RP` (real pairs only, folds 0-4). 88 real pairs, 333 real erroneous summaries; every item is scored by a model
that did not see its article. Trained on an RTX 6000 (about 20-30 min per model); evaluated with
`./run.sh evaluate` (`evaluate_real_cv.py`). The Mac run of fold 3 alone is in `../mac_fold3/` (larger, newer
evaluation set: 2700 items against 2124 here, so its numbers are not identical).

## Main table (full table with all rows: `real_cv_summary.md`)

| Measure | n | released | INJ | RPI | RP |
|---|---|---|---|---|---|
| Real erroneous flagged at 5% false alarms (faithful Injected) | 333 | 0.183 [0.137, 0.236] | 0.258 [0.207, 0.313] | 0.318 [0.261, 0.376] | **0.351 [0.294, 0.409]** |
| Same, articles outside the pairs only | 204 | 0.162 | 0.250 | 0.324 | 0.348 |
| Real erroneous flagged at 1% false alarms | 333 | 0.099 | 0.138 | 0.144 | 0.177 |
| Real erroneous flagged at 10% false alarms | 333 | 0.249 | 0.336 | 0.468 | 0.520 |
| Pairs: erroneous below its correction by > 0.05 | 88 | 0.011 | 0.080 | 0.023 | 0.034 |
| Pairs: same with no article (should stay near released) | 88 | 0.000 | 0.000 | 0.000 | 0.045 |
| Faithful Injected flagged at 0.5 (639) | | 0.005 | 0.028 | 0.042-0.052 | 0.019-0.033 |
| Benchmark AUC Injected / Natural | | 0.995 / 0.996 | 0.997 / 0.995 | 0.997-0.998 / 0.994-0.996 | 0.979-0.985 / 0.995-0.997 |

Paired difference from released, erroneous below its correction by > 0.05: INJ +0.068 [+0.011, +0.131],
RPI +0.011 [-0.024, +0.054], RP +0.023 [-0.020, +0.067]. Summary-only n-gram control: 0.477 (chance 0.5).

## Conclusions

1. **Detection of real errors roughly doubles at the same false-alarm rate** (18% to 32-35% at 5%; 25% to 47-52% at
   10%), out-of-fold, and holds on articles that are not part of any pair (16% to 32-35%). The benchmark is kept
   (RP loses a little on Injected: 0.98 against 0.995).
2. **The gain is in detection, not in fine discrimination.** None of the arms separates an erroneous summary from
   its own one-sentence correction much better than the released model (2-8% of pairs); only the `INJ` control is
   above released with an interval above 0, and it uses no real pairs. This agrees with the Mac fold-3 result.
3. **Part of the gain comes from the injected data alone** (`INJ` 25.8%), the rest from the real pairs (RPI 31.8%,
   RP 35.1%). The RP no-article row (0.045) shows a small summary-only signal in RP.
4. Seed 42 for all arms; seeds 13 and 7 confirm RPI and seed 13 confirms RP (see the updates at the top).

## Files

- `real_cv_summary.md`, `real_cv_results.csv`: all measures with bootstrap intervals over articles.
- `scores_*.jsonl`: raw out-of-fold scores (key, probability) for every model and the released verifier.
- `models/verifier_*/`: `all_results.json`, `config.json`, `training_log.jsonl` per model. No weights.
- `training_logs/`: learning curves (`*.jsonl`, held-out checks every 1000 steps) and console logs per model.
- `logs/`: queue B (seed 42) and queue E (seed 13 INJ/RPI) and queue F (seed 13 RP) step and console logs.
