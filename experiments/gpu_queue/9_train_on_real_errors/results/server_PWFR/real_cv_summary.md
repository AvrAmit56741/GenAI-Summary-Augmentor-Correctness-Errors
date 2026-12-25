# Experiment 9: training on real errors, out-of-fold results

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 4096.
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.

| Measure | n | released | RPI seed 42 |
|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.011 [0.000, 0.037] | 0.080 [0.023, 0.144] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.625 [0.517, 0.739] | 0.523 [0.420, 0.629] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.011 [0.000, 0.036] |
| pairs: erroneous flagged at 0.5 | 88 | 0.068 [0.022, 0.128] | 0.432 [0.311, 0.562] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 [0.000, 0.150] | 0.318 [0.136, 0.500] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.182 [0.000, 0.364] | 0.318 [0.136, 0.500] |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 [0.049, 0.106] | 0.336 [0.284, 0.395] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.099 [0.067, 0.134] | 0.114 [0.080, 0.151] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.183 [0.137, 0.236] | 0.276 [0.226, 0.329] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.249 [0.193, 0.309] | 0.396 [0.341, 0.456] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.265 [0.205, 0.327] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.477 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural |
|---|---|---|---|---|
| released | all | 0.005 | 0.995 | 0.996 |
| RPI seed 42 | 0 | 0.072 | 0.999 | 0.997 |
| RPI seed 42 | 1 | 0.075 | 0.999 | 0.997 |
| RPI seed 42 | 2 | 0.077 | 0.999 | 0.996 |
| RPI seed 42 | 3 | 0.080 | 0.999 | 0.996 |
| RPI seed 42 | 4 | 0.050 | 0.999 | 0.997 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| RPI seed 42 | +0.068 | [+0.011, +0.138] |
