# Experiment 12: a Hebrew LLM as the verifier, out-of-fold results

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 4096.
Scoring: the whole summary at once.
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.
The n column is the full count; a cell with its own (n=...) covers fewer items, because not all folds of that arm were found.

| Measure | n | released | LINJ seed 42 | LRPI seed 42 | LZS seed 42 |
|---|---|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.011 [0.000, 0.037] | 0.102 [0.046, 0.169] | 0.102 [0.043, 0.173] | 0.000 [0.000, 0.000] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.625 [0.517, 0.739] | 0.375 [0.273, 0.483] | 0.398 [0.309, 0.494] | 0.273 [0.179, 0.374] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.091 [0.035, 0.152] | 0.011 [0.000, 0.037] | 0.057 [0.012, 0.107] |
| pairs: erroneous flagged at 0.5 | 88 | 0.068 [0.022, 0.128] | 0.273 [0.165, 0.388] | 0.682 [0.568, 0.791] | 0.000 [0.000, 0.000] |
| changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | 88 | 0.102 [0.043, 0.177] | 0.352 [0.253, 0.450] | 0.284 [0.191, 0.386] | 0.159 [0.084, 0.247] |
| changed sentence alone: erroneous sentence flagged at 0.5 | 88 | 0.091 [0.034, 0.158] | 0.227 [0.139, 0.318] | 0.307 [0.202, 0.418] | 0.068 [0.022, 0.129] |
| changed sentence alone: corrected sentence flagged at 0.5 | 88 | 0.057 [0.011, 0.113] | 0.114 [0.046, 0.194] | 0.159 [0.086, 0.244] | 0.045 [0.011, 0.095] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 [0.000, 0.150] | 0.136 [0.000, 0.300] | 0.500 [0.308, 0.700] | 0.000 [0.000, 0.000] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.182 [0.000, 0.364] | 0.045 [0.000, 0.150] | 0.364 [0.182, 0.550] | 0.000 [0.000, 0.000] |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 [0.049, 0.106] | 0.204 [0.159, 0.248] | 0.492 [0.436, 0.551] | 0.003 [0.000, 0.010] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.099 [0.067, 0.134] | 0.024 [0.008, 0.043] | 0.090 [0.061, 0.121] | 0.003 [0.000, 0.010] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.183 [0.137, 0.236] | 0.177 [0.137, 0.219] | 0.360 [0.309, 0.414] | 0.012 [0.000, 0.035] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.249 [0.193, 0.309] | 0.273 [0.228, 0.320] | 0.508 [0.451, 0.567] | 0.036 [0.015, 0.063] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.186 [0.133, 0.244] | 0.333 [0.268, 0.400] | 0.020 [0.000, 0.056] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.477 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs (200): copy below its original by more than 0.05 |
|---|---|---|---|---|---|
| released | all | 0.005 | 0.995 | 0.996 | 0.650 |
| LINJ seed 42 | all | 0.063 | 0.998 | 0.994 | 0.880 |
| LRPI seed 42 | 0 | 0.077 | 0.999 | 0.996 | 0.860 |
| LRPI seed 42 | 1 | 0.083 | 0.997 | 0.996 | 0.880 |
| LRPI seed 42 | 2 | 0.094 | 0.997 | 0.997 | 0.850 |
| LRPI seed 42 | 3 | 0.088 | 0.999 | 0.996 | 0.870 |
| LRPI seed 42 | 4 | 0.103 | 0.999 | 0.995 | 0.865 |
| LZS seed 42 | all | 0.014 | 0.789 | 0.915 | 0.165 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| LINJ seed 42 | +0.091 | [+0.031, +0.159] |
| LRPI seed 42 | +0.091 | [+0.024, +0.163] |
| LZS seed 42 | -0.011 | [-0.037, +0.000] |
