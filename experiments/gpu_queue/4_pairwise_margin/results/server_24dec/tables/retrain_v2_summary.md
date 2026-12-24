# retrain_v2: results on held-out articles

Evaluation file: `eval_balanced_heldout.csv`: 105 faithful summaries; pairs per group: k1 599, k2 200, k3 200, k4 200, all 1199, hebrew_specific 259, generic 158, negation 182, all_no_negation 673, k1_no_negation 417.
Mean over seeds; 95% interval over articles in brackets; range over seeds in parentheses.

## Primary: copy scored lower than its own original by more than 0.05 (share of pairs)

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 1 | 0.573 [0.514, 0.628] | 0.830 [0.753, 0.899] | 0.850 [0.754, 0.929] | 0.950 [0.902, 0.988] | 0.725 [0.664, 0.776] | 0.359 [0.287, 0.436] | 0.563 [0.473, 0.654] | 0.885 [0.806, 0.949] | 0.560 [0.481, 0.636] | 0.436 [0.373, 0.503] |
| released | 1 | 0.332 [0.283, 0.383] | 0.560 [0.457, 0.657] | 0.735 [0.652, 0.815] | 0.790 [0.694, 0.880] | 0.514 [0.455, 0.572] | 0.093 [0.058, 0.130] | 0.171 [0.094, 0.255] | 0.813 [0.753, 0.872] | 0.247 [0.177, 0.317] | 0.122 [0.084, 0.164] |

## Paired AUC, originals against their copies

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 1 | 0.832 [0.807, 0.859] | 0.944 [0.910, 0.972] | 0.963 [0.939, 0.985] | 0.991 [0.977, 0.999] | 0.901 [0.880, 0.921] | 0.727 [0.690, 0.769] | 0.826 [0.781, 0.874] | 0.972 [0.953, 0.989] | 0.823 [0.788, 0.862] | 0.768 [0.737, 0.803] |
| released | 1 | 0.711 [0.685, 0.741] | 0.835 [0.787, 0.884] | 0.893 [0.850, 0.936] | 0.924 [0.873, 0.971] | 0.799 [0.768, 0.831] | 0.605 [0.582, 0.639] | 0.675 [0.620, 0.736] | 0.921 [0.889, 0.952] | 0.701 [0.655, 0.751] | 0.633 [0.605, 0.667] |

## Secondary, unpaired: AUC against all faithful summaries

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 1 | 0.844 | 0.946 | 0.963 | 0.982 | 0.904 | 0.779 | 0.810 | 0.964 | 0.844 | 0.791 |
| released | 1 | 0.727 | 0.834 | 0.900 | 0.921 | 0.806 | 0.658 | 0.607 | 0.930 | 0.699 | 0.638 |

## Secondary, unpaired: flagged at 5% false alarms

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 1 | 0.588 | 0.845 | 0.910 | 0.960 | 0.746 | 0.378 | 0.538 | 0.929 | 0.575 | 0.439 |
| released | 1 | 0.444 | 0.640 | 0.800 | 0.845 | 0.603 | 0.236 | 0.297 | 0.868 | 0.377 | 0.259 |

## Sanity checks per model

| run | seed | AUC on the Hebrew-article part of the released test split | share of score variance explained by the article alone |
|---|---|---|---|
| PWF | 42 | nan | 0.160 |
| released | 0 | nan | 0.263 |

## Planned comparisons (difference between two runs)

| comparison | group | difference in primary measure | 95% interval | paired-AUC difference | 95% interval | seeds |
|---|---|---|---|---|---|---|
| PWF minus released | all_no_negation | +0.314 | [+0.234, +0.389] | +0.122 | [+0.087, +0.159] | 1 vs 1 |
| PWF minus released | k1_no_negation | +0.314 | [+0.255, +0.371] | +0.135 | [+0.107, +0.165] | 1 vs 1 |
| PWF minus released | hebrew_specific | +0.266 | [+0.209, +0.329] | +0.122 | [+0.086, +0.156] | 1 vs 1 |
| PWF minus released | all | +0.211 | [+0.151, +0.271] | +0.102 | [+0.076, +0.129] | 1 vs 1 |

## Stage 1 (B1 seed 42)

Not evaluated yet (needs the stage-1 model and the released verifier in results/scores).
