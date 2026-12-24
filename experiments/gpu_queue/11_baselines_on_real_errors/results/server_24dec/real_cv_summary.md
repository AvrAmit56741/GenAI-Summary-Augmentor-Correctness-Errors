# Baselines on the real errors (no training on these data)

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 4096.
Scoring: the whole summary at once.
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.
The n column is the full count; a cell with its own (n=...) covers fewer items, because not all folds of that arm were found.

| Measure | n | released | HEntailment | HebNLI |
|---|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.011 [0.000, 0.037] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.636 [0.535, 0.744] | 0.477 [0.364, 0.583] | 0.580 [0.484, 0.677] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| pairs: erroneous flagged at 0.5 | 88 | 0.068 [0.022, 0.128] | 0.739 [0.632, 0.835] | 0.989 [0.962, 1.000] |
| changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | 88 | 0.102 [0.043, 0.177] | 0.045 [0.011, 0.093] | 0.000 [0.000, 0.000] |
| changed sentence alone: erroneous sentence flagged at 0.5 | 88 | 0.091 [0.034, 0.158] | 0.659 [0.553, 0.758] | 1.000 [1.000, 1.000] |
| changed sentence alone: corrected sentence flagged at 0.5 | 88 | 0.057 [0.011, 0.113] | 0.602 [0.494, 0.707] | 1.000 [1.000, 1.000] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 [0.000, 0.150] | 0.682 [0.500, 0.850] | 0.955 [0.850, 1.000] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.182 [0.000, 0.364] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 [0.049, 0.106] | 0.676 [0.608, 0.733] | 0.988 [0.971, 1.000] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.099 [0.067, 0.134] | 0.006 [0.000, 0.019] | 0.000 [0.000, 0.000] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.183 [0.137, 0.236] | 0.021 [0.006, 0.042] | 0.000 [0.000, 0.000] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.249 [0.193, 0.309] | 0.036 [0.016, 0.061] | 0.006 [0.000, 0.019] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.029 [0.005, 0.059] | 0.000 [0.000, 0.000] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.477 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs (200): copy below its original by more than 0.05 |
|---|---|---|---|---|---|
| released | all | 0.005 | 0.995 | 0.996 | 0.650 |
| HEntailment | all | 0.612 | 0.500 | 0.881 | 0.015 |
| HebNLI | all | 0.991 | 0.488 | 0.614 | 0.025 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| HEntailment | -0.011 | [-0.037, +0.000] |
| HebNLI | -0.011 | [-0.037, +0.000] |
