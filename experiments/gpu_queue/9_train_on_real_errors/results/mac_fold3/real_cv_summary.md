# Experiment 9: training on real errors, out-of-fold results

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 3072.
Scoring: the whole summary at once.
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.
The n column is the full count; a cell with its own (n=...) covers fewer items, because not all folds of that arm were found.

| Measure | n | released | PILOTINJ seed 42 | RPI seed 42 (PARTIAL) |
|---|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.011 [0.000, 0.037] | 0.057 [0.011, 0.120] | 0.000 [0.000, 0.000] (n=18) |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.614 [0.506, 0.723] | 0.568 [0.459, 0.671] | 0.778 [0.500, 1.000] (n=18) |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] (n=18) |
| pairs: erroneous flagged at 0.5 | 88 | 0.068 [0.022, 0.128] | 0.239 [0.132, 0.351] | 0.333 [0.136, 0.600] (n=18) |
| changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | 88 | 0.102 [0.043, 0.177] | 0.170 [0.090, 0.256] | 0.167 [0.000, 0.385] (n=18) |
| changed sentence alone: erroneous sentence flagged at 0.5 | 88 | 0.091 [0.034, 0.158] | 0.250 [0.156, 0.356] | 0.222 [0.048, 0.467] (n=18) |
| changed sentence alone: corrected sentence flagged at 0.5 | 88 | 0.057 [0.011, 0.113] | 0.159 [0.082, 0.253] | 0.056 [0.000, 0.200] (n=18) |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 [0.000, 0.150] | 0.136 [0.000, 0.300] | 0.375 [0.125, 0.667] (n=8) |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.182 [0.000, 0.364] | 0.136 [0.000, 0.300] | 0.500 [0.200, 0.833] (n=8) |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 [0.049, 0.106] | 0.195 [0.151, 0.246] | 0.275 [0.177, 0.370] (n=69) |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.099 [0.067, 0.134] | 0.057 [0.033, 0.085] | 0.203 [0.111, 0.295] (n=69) |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.180 [0.135, 0.230] | 0.183 [0.140, 0.232] | 0.304 [0.206, 0.400] (n=69) |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.249 [0.194, 0.309] | 0.234 [0.189, 0.284] | 0.406 [0.319, 0.500] (n=69) |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.196 [0.141, 0.256] | 0.261 [0.143, 0.377] (n=46) |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.500 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs (200): copy below its original by more than 0.05 |
|---|---|---|---|---|---|
| released | all | 0.005 | 0.995 | 0.996 | 0.650 |
| PILOTINJ seed 42 | all | 0.061 | 0.998 | 0.996 | 0.815 |
| RPI seed 42 | 3 | 0.044 | 0.998 | 0.995 | 0.810 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| PILOTINJ seed 42 | +0.045 | [-0.011, +0.112] |
