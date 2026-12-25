# Experiment 10: sentence-level verifier, out-of-fold results

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 4096.
Scoring: each sentence of the summary against the article; the summary's score is its lowest sentence score (sentences under four words are skipped).
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.
The n column is the full count; a cell with its own (n=...) covers fewer items, because not all folds of that arm were found.

| Measure | n | released | SINJ seed 42 | SRPI seed 42 | SRP seed 42 |
|---|---|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.034 [0.000, 0.078] | 0.034 [0.000, 0.077] | 0.023 [0.000, 0.059] | 0.023 [0.000, 0.056] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.114 [0.056, 0.185] | 0.148 [0.072, 0.227] | 0.102 [0.045, 0.169] | 0.125 [0.059, 0.196] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| pairs: erroneous flagged at 0.5 | 88 | 0.420 [0.301, 0.549] | 0.807 [0.707, 0.895] | 0.795 [0.698, 0.889] | 0.830 [0.730, 0.918] |
| changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | 88 | 0.102 [0.043, 0.177] | 0.330 [0.230, 0.429] | 0.352 [0.256, 0.456] | 0.205 [0.129, 0.292] |
| changed sentence alone: erroneous sentence flagged at 0.5 | 88 | 0.091 [0.034, 0.158] | 0.386 [0.280, 0.494] | 0.432 [0.319, 0.547] | 0.352 [0.253, 0.453] |
| changed sentence alone: corrected sentence flagged at 0.5 | 88 | 0.057 [0.011, 0.113] | 0.330 [0.234, 0.419] | 0.318 [0.225, 0.411] | 0.239 [0.145, 0.330] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.136 [0.000, 0.273] | 0.727 [0.542, 0.900] | 0.727 [0.542, 0.900] | 0.682 [0.500, 0.864] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.091 [0.000, 0.200] | 0.091 [0.000, 0.227] | 0.136 [0.000, 0.273] | 0.182 [0.042, 0.364] |
| real erroneous summaries flagged at 0.5 | 333 | 0.429 [0.367, 0.502] | 0.721 [0.667, 0.776] | 0.775 [0.726, 0.821] | 0.733 [0.677, 0.788] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.168 [0.125, 0.213] | 0.102 [0.067, 0.139] | 0.105 [0.068, 0.144] | 0.141 [0.097, 0.186] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.267 [0.213, 0.326] | 0.222 [0.174, 0.272] | 0.264 [0.211, 0.322] | 0.294 [0.238, 0.352] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.378 [0.313, 0.447] | 0.300 [0.242, 0.361] | 0.375 [0.314, 0.439] | 0.363 [0.304, 0.426] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.240 [0.172, 0.313] | 0.206 [0.150, 0.263] | 0.255 [0.187, 0.327] | 0.265 [0.200, 0.330] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.477 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs (200): copy below its original by more than 0.05 |
|---|---|---|---|---|---|
| released | all | 0.150 | 0.980 | 0.996 | 0.580 |
| SINJ seed 42 | all | 0.645 | 0.991 | 0.996 | 0.505 |
| SRPI seed 42 | 0 | 0.670 | 0.990 | 0.996 | 0.500 |
| SRPI seed 42 | 1 | 0.631 | 0.991 | 0.997 | 0.525 |
| SRPI seed 42 | 2 | 0.638 | 0.988 | 0.997 | 0.545 |
| SRPI seed 42 | 3 | 0.681 | 0.991 | 0.996 | 0.480 |
| SRPI seed 42 | 4 | 0.670 | 0.990 | 0.996 | 0.460 |
| SRP seed 42 | 0 | 0.676 | 0.922 | 0.996 | 0.250 |
| SRP seed 42 | 1 | 0.518 | 0.959 | 0.996 | 0.325 |
| SRP seed 42 | 2 | 0.496 | 0.935 | 0.997 | 0.360 |
| SRP seed 42 | 3 | 0.534 | 0.942 | 0.996 | 0.330 |
| SRP seed 42 | 4 | 0.557 | 0.931 | 0.997 | 0.320 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| SINJ seed 42 | +0.000 | [-0.046, +0.046] |
| SRPI seed 42 | -0.011 | [-0.063, +0.036] |
| SRP seed 42 | -0.011 | [-0.062, +0.040] |
