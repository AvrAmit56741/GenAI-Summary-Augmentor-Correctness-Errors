# Experiment 10: sentence-level verifier, out-of-fold results

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 4096.
Scoring: the whole summary at once.
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.
The n column is the full count; a cell with its own (n=...) covers fewer items, because not all folds of that arm were found.

| Measure | n | released | SINJ seed 42 | SRPI seed 42 | SRP seed 42 |
|---|---|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.011 [0.000, 0.037] | 0.023 [0.000, 0.060] | 0.034 [0.000, 0.080] | 0.011 [0.000, 0.037] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.625 [0.517, 0.739] | 0.557 [0.449, 0.660] | 0.625 [0.521, 0.730] | 0.659 [0.562, 0.761] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.011 [0.000, 0.035] |
| pairs: erroneous flagged at 0.5 | 88 | 0.068 [0.022, 0.128] | 0.057 [0.011, 0.119] | 0.068 [0.019, 0.132] | 0.057 [0.012, 0.114] |
| changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | 88 | 0.102 [0.043, 0.177] | 0.330 [0.230, 0.429] | 0.352 [0.256, 0.456] | 0.205 [0.129, 0.292] |
| changed sentence alone: erroneous sentence flagged at 0.5 | 88 | 0.091 [0.034, 0.158] | 0.386 [0.280, 0.494] | 0.432 [0.319, 0.547] | 0.352 [0.253, 0.453] |
| changed sentence alone: corrected sentence flagged at 0.5 | 88 | 0.057 [0.011, 0.113] | 0.330 [0.234, 0.419] | 0.318 [0.225, 0.411] | 0.239 [0.145, 0.330] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 [0.000, 0.150] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.182 [0.000, 0.364] | 0.045 [0.000, 0.150] | 0.227 [0.000, 0.458] | 0.227 [0.000, 0.462] |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 [0.049, 0.106] | 0.033 [0.014, 0.054] | 0.042 [0.021, 0.066] | 0.051 [0.028, 0.076] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.099 [0.067, 0.134] | 0.072 [0.043, 0.104] | 0.081 [0.054, 0.112] | 0.069 [0.044, 0.098] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.183 [0.137, 0.236] | 0.138 [0.103, 0.177] | 0.186 [0.139, 0.239] | 0.213 [0.155, 0.277] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.249 [0.193, 0.309] | 0.228 [0.182, 0.279] | 0.297 [0.235, 0.364] | 0.288 [0.224, 0.357] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.157 [0.110, 0.208] | 0.157 [0.109, 0.209] | 0.191 [0.128, 0.257] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.477 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs (200): copy below its original by more than 0.05 |
|---|---|---|---|---|---|
| released | all | 0.005 | 0.995 | 0.996 | 0.650 |
| SINJ seed 42 | all | 0.003 | 0.999 | 0.996 | 0.700 |
| SRPI seed 42 | 0 | 0.006 | 0.998 | 0.996 | 0.725 |
| SRPI seed 42 | 1 | 0.005 | 0.999 | 0.997 | 0.685 |
| SRPI seed 42 | 2 | 0.005 | 0.997 | 0.997 | 0.670 |
| SRPI seed 42 | 3 | 0.005 | 0.996 | 0.996 | 0.650 |
| SRPI seed 42 | 4 | 0.005 | 0.996 | 0.996 | 0.660 |
| SRP seed 42 | 0 | 0.005 | 0.991 | 0.996 | 0.590 |
| SRP seed 42 | 1 | 0.003 | 0.988 | 0.996 | 0.605 |
| SRP seed 42 | 2 | 0.006 | 0.991 | 0.997 | 0.580 |
| SRP seed 42 | 3 | 0.006 | 0.992 | 0.996 | 0.610 |
| SRP seed 42 | 4 | 0.005 | 0.988 | 0.997 | 0.595 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| SINJ seed 42 | +0.011 | [+0.000, +0.036] |
| SRPI seed 42 | +0.023 | [+0.000, +0.058] |
| SRP seed 42 | +0.000 | [+0.000, +0.000] |
