# Experiment 4 results: PWF (pairwise margin from the released verifier), seed 42 (server run, 24 Dec 2026)

`PWF` = pairwise margin training on article / faithful summary / injected copy pairs (4000 pairs, 3 epochs, one extra
faithful summary per step), initialised from the released verifier. RTX 6000 Ada, 242 min, best checkpoint by
held-out selection pairs; then `./run.sh evaluate` (shared `verifier_retrain_sparse_errors` evaluation) and the
matched false-alarm test on real errors. One seed; seed 13 is queued (queue K).

## Main numbers (CPWF = experiment 6, the same training from the clean CJ model)

| Test | Target | released | CPWF | PWF |
|---|---|---|---|---|
| Benchmark AUC Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.999 / 0.995 | 0.999 / 0.996 |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.559 pass | **0.538 pass** |
| Held-out articles, one error: copy below its original by > 0.05 | | 0.332 | 0.596 | 0.573 |
| Same, one Hebrew-specific error | | 0.093 | 0.402 | 0.359 |
| 1-4 errors without negation: difference from released | | | +0.336 [+0.253, +0.413] | +0.314 [+0.234, +0.389] |
| Paired AUC, 1-4 errors | | 0.799 | 0.908 | 0.901 |
| False alarms on faithful Injected (threshold 0.5) | at most 0.05 | 0.005 | 0.059 fail | **0.041 pass** |
| Real erroneous flagged at 5% false alarms (333) | | 18.0% | 22.2% | **27.3%** |
| Same, articles not in the released training file | | 19.5% | 25.9% | 32.2% |
| Real erroneous flagged at 10% false alarms | | 24.9% | 34.8% | 31.5% |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.622 | 0.631 fail |
| Injected AUC with the wrong article / no article | | 0.960 / 0.946 | 0.862 / 0.746 | 0.932 / 0.955 |

## Conclusions

1. **PWF is the first model that passes both the one-edit test (0.538, target 0.50) and the false-alarm target
   (4.1%)** while keeping the benchmark. The single-error gain over released is large and its interval is far from 0.
2. **On real errors it also improves at a matched false-alarm rate** (18.0% to 27.3% at 5%), more than CPWF, though
   less than training on real pairs (experiment 9: RPI 31.5-31.8%, RP 35.1%, two seeds each).
3. Unlike CPWF, PWF does not lean more on the article (wrong-article AUC 0.932, no-article 0.955): the released
   starting point keeps its summary-only signal.
4. Two sources stays below target (0.631).
5. One seed. Next: seed 13 (queue K) and PWF-scale pairs plus the real pairs, cross-validated (`PWFR`, queues J/J2).

## Files

- `tables/`: acceptance and retrain_v2 summaries with bootstrap intervals (released and PWF).
- `eval/`: per-item scores and reports (held-out pairs, benchmark, k-sensitivity, two sources, matched false-alarm
  test on real errors). IDs and probabilities only; two-sources files hold single edit words.
- `scores/`: cached scores read by the evaluation.
- `models/verifier_PWF_seed42/`: `all_results.json`, `config.json`, `training_log.jsonl`. No weights.
- `training_logs/`: learning curve (held-out checks every 1000 steps) and console log.
- `logs/`: queue G step and console logs.
