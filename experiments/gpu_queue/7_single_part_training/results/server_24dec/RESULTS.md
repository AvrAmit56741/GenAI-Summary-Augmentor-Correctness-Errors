# Experiment 7 results: training on one data part, `CI` and `CN` seed 42 (server run, 24 Dec 2026)

`CI` = released recipe on the Israeli (Injected-style) part only, `CN` = on the news (Natural-style) part only;
both without the real-error articles. Trained on an RTX 4090; evaluated with `./run.sh evaluate` (shared folder
`experiments/gpu_queue/released_recipe/results/`) and `exp_real_errors_matched_fpr.py`. `CJ` = both parts
(experiment 8).

## Main table

| Test | Target | released | CI | CN | CJ (3 seeds) |
|---|---|---|---|---|---|
| Benchmark AUC, Injected | >= 0.98 | 0.995 | 0.997 | **0.597** | 0.997 |
| Benchmark AUC, Natural | >= 0.98 | 0.995 | **0.682** | 0.996 | 0.995 |
| One edit flagged at 5% false alarms | >= 0.50 | 0.179 | 0.192 | 0.036 | 0.214 |
| Two sources AUC | >= 0.75 | 0.556 | 0.557 | 0.509 | 0.566 |
| False alarms on faithful Injected (0.5) | <= 0.05 | 0.005 | 0.009 | 0.609 | 0.030 |
| Real erroneous flagged at 0.5 (333) | reported | 0.075 | 0.066 | 0.646 | 0.113 |
| Real erroneous flagged at 5% false alarms | reported | 0.180 | 0.177 | 0.033 | 0.152 |
| Held-out copy below its original by > 0.05, all | above released | 0.514 | 0.526 | 0.046 | 0.554 |
| Paired AUC, 1-4 errors | | 0.799 | 0.822 | 0.510 | 0.816 |
| Share of score variance explained by the article alone | | 0.263 | 0.262 | 0.990 | 0.249-0.266 |

Planned comparisons (held-out primary measure, 95% intervals over articles): CI minus CJ, without negation
-0.062 [-0.105, -0.021]; generic families -0.082 [-0.124, -0.039]; CN minus released, all -0.468 [-0.526, -0.411].

## Conclusions

1. **Each part teaches only its own benchmark.** `CI` keeps Injected (0.997) but fails Natural (0.682); `CN` keeps
   Natural (0.996) but fails Injected (0.597). Both parts are needed for the released model's two benchmark numbers.
2. **`CN` does not learn to read the summary against the article**: its score is explained almost entirely by the
   article (variance share 0.99), it flags 61% of faithful summaries, and it does not separate an erroneous copy
   from its original (paired AUC 0.51).
3. **`CI` is close to `CJ` on the injected pairs and real errors** (17.7% at 5% false alarms) but slightly weaker
   on held-out pairs without negation (-0.06, interval below 0).
4. One seed per arm.

## Files

- `tables/`, `scores/`, `eval/`, `models/verifier_C{I,N}_seed42/`, `logs/` (queue D): same layout as experiment 8.
