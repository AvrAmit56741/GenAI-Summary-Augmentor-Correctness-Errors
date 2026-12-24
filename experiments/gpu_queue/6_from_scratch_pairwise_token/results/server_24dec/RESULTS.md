# Experiment 6 results: CPWF (pairwise training from the clean CJ model), seed 42 (server run, 24 Dec 2026)

`CPWF` = pairwise margin training on article / faithful summary / injected copy pairs, initialised from the
clean released-recipe model `CJ_seed42` (experiment 8) instead of the released verifier. Trained on an RTX 4090
for 192 min (12,000 steps, best checkpoint by held-out selection pairs), then `./run.sh evaluate` and the matched
false-alarm test on real errors. One seed. The earlier run that was cut off at step 7000 is in
`../server_24dec_interrupted/`.

## Main numbers

| Test | released | CPWF |
|---|---|---|
| Benchmark AUC Injected / Natural | 0.995 / 0.995 | 0.999 / 0.995 |
| Held-out articles, one error: copy below its original by > 0.05 | 0.332 | **0.596** [0.538, 0.652] |
| Same, one Hebrew-specific error | 0.093 | **0.402** |
| Same, 1-4 errors without negation | 0.247 | **0.582** (difference +0.336 [+0.253, +0.413]) |
| Paired AUC, 1-4 errors | 0.799 | 0.908 |
| Injected AUC with the wrong article / with no article | 0.960 / 0.946 | 0.862 / 0.746 |
| Share of score variance explained by the article alone | 0.263 | 0.157 |
| False alarms on faithful Injected (threshold 0.5), target at most 0.05 | 0.005 | **0.059 (fail)** |
| Real erroneous summaries flagged at 5% false alarms (333) | 18.0% | 22.2% |
| Same, at 10% false alarms | 24.9% | 34.8% |
| Same summary, two sources (AUC), target at least 0.75 | 0.556 | 0.622 (fail) |

## Conclusions

1. **Pairwise training closes most of the single-error gap on injected errors**: one-error detection goes from
   0.33 to 0.60 and Hebrew-specific one-error detection from 0.09 to 0.40, with intervals far from zero, and the
   benchmark is kept.
2. **The model relies more on the article**: lower AUC with a wrong or missing article and less variance explained
   by the article alone, i.e. it checks the summary against the source more than the released model does.
3. **The cost is false alarms (5.9% at 0.5) and the gain on real errors is small** at a matched false-alarm rate
   (18.0% to 22.2% at 5%). Training on real pairs (experiment 9, RPI 31.5-31.8% on two seeds) does more for real
   errors; combining the two is the natural next run.
4. The two-sources test stays below its target (0.622).
5. One seed.

## Files

- `tables/`: acceptance and retrain_v2 summaries (with bootstrap intervals).
- `eval/`: per-item scores and reports (held-out pairs, benchmark, k-sensitivity, two sources, matched
  false-alarm test on real errors). IDs and probabilities only; two-sources files hold single edit words.
- `scores/`: the cached scores the evaluation scripts read.
- `models/verifier_CPWF_seed42/`: `all_results.json`, `config.json`, `training_log.jsonl`. No weights.
- `training_logs/`: learning curve (held-out checks every 1000 steps) and console log.
- `logs/`: queue F step and console logs (queue F continues with experiment 9 RP seed 13).
