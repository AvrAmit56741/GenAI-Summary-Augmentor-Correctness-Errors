# retrain_v2: results on held-out articles

Evaluation file: `eval_balanced_heldout.csv`: 105 faithful summaries; pairs per group: k1 599, k2 200, k3 200, k4 200, all 1199, hebrew_specific 259, generic 158, negation 182, all_no_negation 673, k1_no_negation 417.
Mean over seeds; 95% interval over articles in brackets; range over seeds in parentheses.

## Primary: copy scored lower than its own original by more than 0.05 (share of pairs)

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 3 | 0.586 [0.529, 0.641] (0.573-0.594) | 0.827 [0.757, 0.888] (0.805-0.845) | 0.860 [0.766, 0.933] (0.850-0.875) | 0.932 [0.881, 0.975] (0.900-0.950) | 0.729 [0.671, 0.780] (0.722-0.741) | 0.399 [0.329, 0.473] (0.359-0.421) | 0.572 [0.487, 0.660] (0.563-0.589) | 0.864 [0.785, 0.933] (0.841-0.885) | 0.583 [0.509, 0.655] (0.560-0.602) | 0.464 [0.404, 0.527] (0.436-0.482) |
| released | 1 | 0.332 [0.283, 0.383] | 0.560 [0.457, 0.657] | 0.735 [0.652, 0.815] | 0.790 [0.694, 0.880] | 0.514 [0.455, 0.572] | 0.093 [0.058, 0.130] | 0.171 [0.094, 0.255] | 0.813 [0.753, 0.872] | 0.247 [0.177, 0.317] | 0.122 [0.084, 0.164] |

## Paired AUC, originals against their copies

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 3 | 0.825 [0.802, 0.851] (0.822-0.832) | 0.941 [0.907, 0.968] (0.937-0.944) | 0.961 [0.938, 0.982] (0.959-0.963) | 0.990 [0.980, 0.998] (0.990-0.991) | 0.896 [0.877, 0.916] (0.894-0.901) | 0.721 [0.687, 0.761] (0.711-0.727) | 0.817 [0.776, 0.864] (0.808-0.826) | 0.970 [0.951, 0.986] (0.965-0.972) | 0.816 [0.783, 0.850] (0.809-0.823) | 0.758 [0.732, 0.789] (0.751-0.768) |
| released | 1 | 0.711 [0.685, 0.741] | 0.835 [0.787, 0.884] | 0.893 [0.850, 0.936] | 0.924 [0.873, 0.971] | 0.799 [0.768, 0.831] | 0.605 [0.582, 0.639] | 0.675 [0.620, 0.736] | 0.921 [0.889, 0.952] | 0.701 [0.655, 0.751] | 0.633 [0.605, 0.667] |

## Secondary, unpaired: AUC against all faithful summaries

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 3 | 0.840 (0.835-0.844) | 0.944 (0.942-0.946) | 0.960 (0.957-0.963) | 0.982 (0.980-0.985) | 0.901 (0.899-0.904) | 0.766 (0.745-0.779) | 0.823 (0.810-0.831) | 0.960 (0.948-0.967) | 0.841 (0.835-0.846) | 0.787 (0.778-0.793) |
| released | 1 | 0.727 | 0.834 | 0.900 | 0.921 | 0.806 | 0.658 | 0.607 | 0.930 | 0.699 | 0.638 |

## Secondary, unpaired: flagged at 5% false alarms

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 3 | 0.598 (0.588-0.618) | 0.847 (0.840-0.855) | 0.908 (0.900-0.915) | 0.962 (0.960-0.965) | 0.752 (0.745-0.765) | 0.396 (0.367-0.444) | 0.559 (0.538-0.570) | 0.919 (0.907-0.929) | 0.592 (0.575-0.620) | 0.458 (0.439-0.492) |
| released | 1 | 0.444 | 0.640 | 0.800 | 0.845 | 0.603 | 0.236 | 0.297 | 0.868 | 0.377 | 0.259 |

## Sanity checks per model

| run | seed | AUC on the Hebrew-article part of the released test split | share of score variance explained by the article alone |
|---|---|---|---|
| PWF | 7 | nan | 0.147 |
| PWF | 13 | nan | 0.162 |
| PWF | 42 | nan | 0.160 |
| released | 0 | nan | 0.263 |

## Planned comparisons (difference between two runs)

| comparison | group | difference in primary measure | 95% interval | paired-AUC difference | 95% interval | seeds |
|---|---|---|---|---|---|---|
| PWF minus released | all_no_negation | +0.336 | [+0.255, +0.410] | +0.115 | [+0.081, +0.151] | 3 vs 1 |
| PWF minus released | k1_no_negation | +0.342 | [+0.284, +0.397] | +0.126 | [+0.100, +0.152] | 3 vs 1 |
| PWF minus released | hebrew_specific | +0.306 | [+0.247, +0.366] | +0.116 | [+0.084, +0.145] | 3 vs 1 |
| PWF minus released | all | +0.216 | [+0.155, +0.275] | +0.098 | [+0.072, +0.123] | 3 vs 1 |

## Stage 1 (B1 seed 42)

Not evaluated yet (needs the stage-1 model and the released verifier in results/scores).
