# Summary-only encoder on the real errors (it never sees the article)

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 3072.
Scoring: the whole summary at once.
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.

| Measure | n | released | summary-only |
|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.011 [0.000, 0.037] | 0.045 [0.011, 0.094] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.614 [0.506, 0.723] | 0.670 [0.560, 0.780] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.045 [0.011, 0.094] |
| pairs: erroneous flagged at 0.5 | 88 | 0.068 [0.022, 0.128] | 0.193 [0.104, 0.298] |
| changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | 88 | 0.102 [0.043, 0.177] | 0.125 [0.060, 0.202] |
| changed sentence alone: erroneous sentence flagged at 0.5 | 88 | 0.091 [0.034, 0.158] | 0.625 [0.518, 0.724] |
| changed sentence alone: corrected sentence flagged at 0.5 | 88 | 0.057 [0.011, 0.113] | 0.636 [0.531, 0.734] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 [0.000, 0.150] | 0.136 [0.000, 0.308] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.182 [0.000, 0.364] | 0.182 [0.000, 0.346] |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 [0.049, 0.106] | 0.162 [0.123, 0.204] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.099 [0.067, 0.134] | 0.054 [0.032, 0.079] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.180 [0.135, 0.230] | 0.228 [0.182, 0.277] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.249 [0.194, 0.309] | 0.399 [0.340, 0.460] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.235 [0.177, 0.297] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.500 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs (200): copy below its original by more than 0.05 |
|---|---|---|---|---|---|
| released | all | 0.005 | 0.995 | 0.996 | 0.650 |
| summary-only | all | 0.022 | 0.996 | 0.963 | 0.695 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| summary-only | +0.034 | [-0.012, +0.083] |
