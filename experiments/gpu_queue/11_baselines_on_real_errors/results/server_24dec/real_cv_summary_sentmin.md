# Baselines on the real errors (no training on these data)

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 4096.
Scoring: each sentence of the summary against the article; the summary's score is its lowest sentence score (sentences under four words are skipped).
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.
The n column is the full count; a cell with its own (n=...) covers fewer items, because not all folds of that arm were found.

| Measure | n | released | HEntailment | HebNLI |
|---|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.034 [0.000, 0.078] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.114 [0.056, 0.185] | 0.023 [0.000, 0.056] | 0.034 [0.000, 0.077] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| pairs: erroneous flagged at 0.5 | 88 | 0.420 [0.301, 0.549] | 0.955 [0.898, 1.000] | 1.000 [1.000, 1.000] |
| changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | 88 | 0.102 [0.043, 0.177] | 0.045 [0.011, 0.093] | 0.000 [0.000, 0.000] |
| changed sentence alone: erroneous sentence flagged at 0.5 | 88 | 0.091 [0.034, 0.158] | 0.659 [0.553, 0.758] | 1.000 [1.000, 1.000] |
| changed sentence alone: corrected sentence flagged at 0.5 | 88 | 0.057 [0.011, 0.113] | 0.602 [0.494, 0.707] | 1.000 [1.000, 1.000] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.136 [0.000, 0.273] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.091 [0.000, 0.200] | 0.000 [0.000, 0.000] | 0.045 [0.000, 0.115] |
| real erroneous summaries flagged at 0.5 | 333 | 0.429 [0.367, 0.502] | 0.949 [0.919, 0.973] | 1.000 [1.000, 1.000] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.168 [0.125, 0.213] | 0.000 [0.000, 0.000] | 0.009 [0.000, 0.025] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.267 [0.213, 0.326] | 0.024 [0.003, 0.049] | 0.012 [0.000, 0.031] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.378 [0.313, 0.447] | 0.072 [0.037, 0.111] | 0.033 [0.003, 0.074] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.240 [0.172, 0.313] | 0.020 [0.000, 0.053] | 0.000 [0.000, 0.000] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.477 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs (200): copy below its original by more than 0.05 |
|---|---|---|---|---|---|
| released | all | 0.150 | 0.980 | 0.996 | 0.580 |
| HEntailment | all | 0.915 | 0.495 | 0.884 | 0.020 |
| HebNLI | all | 0.994 | 0.489 | 0.615 | 0.025 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| HEntailment | -0.034 | [-0.076, +0.000] |
| HebNLI | -0.034 | [-0.076, +0.000] |
