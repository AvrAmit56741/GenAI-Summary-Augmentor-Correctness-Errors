# retrain_v2: results on held-out articles

Evaluation file: `eval_balanced_heldout.csv`: 105 faithful summaries; pairs per group: k1 599, k2 200, k3 200, k4 200, all 1199, hebrew_specific 259, generic 158, negation 182, all_no_negation 673, k1_no_negation 417.
Mean over seeds; 95% interval over articles in brackets; range over seeds in parentheses.

## Primary: copy scored lower than its own original by more than 0.05 (share of pairs)

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPWF | 1 | 0.596 [0.538, 0.652] | 0.835 [0.764, 0.894] | 0.860 [0.770, 0.936] | 0.955 [0.909, 0.991] | 0.740 [0.682, 0.790] | 0.402 [0.329, 0.475] | 0.563 [0.465, 0.658] | 0.901 [0.832, 0.958] | 0.582 [0.504, 0.656] | 0.463 [0.398, 0.527] |
| SPW | 1 | 0.563 [0.495, 0.625] | 0.765 [0.677, 0.845] | 0.810 [0.694, 0.905] | 0.885 [0.798, 0.948] | 0.691 [0.616, 0.754] | 0.405 [0.332, 0.477] | 0.500 [0.412, 0.585] | 0.841 [0.733, 0.925] | 0.548 [0.471, 0.621] | 0.441 [0.381, 0.503] |
| released | 1 | 0.332 [0.283, 0.383] | 0.560 [0.457, 0.657] | 0.735 [0.652, 0.815] | 0.790 [0.694, 0.880] | 0.514 [0.455, 0.572] | 0.093 [0.058, 0.130] | 0.171 [0.094, 0.255] | 0.813 [0.753, 0.872] | 0.247 [0.177, 0.317] | 0.122 [0.084, 0.164] |

## Paired AUC, originals against their copies

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPWF | 1 | 0.841 [0.819, 0.866] | 0.957 [0.927, 0.981] | 0.968 [0.945, 0.988] | 0.988 [0.973, 0.999] | 0.908 [0.889, 0.925] | 0.747 [0.708, 0.790] | 0.832 [0.786, 0.886] | 0.974 [0.958, 0.989] | 0.837 [0.802, 0.872] | 0.780 [0.751, 0.814] |
| SPW | 1 | 0.792 [0.765, 0.823] | 0.905 [0.865, 0.940] | 0.950 [0.922, 0.974] | 0.977 [0.962, 0.989] | 0.870 [0.845, 0.894] | 0.685 [0.649, 0.732] | 0.773 [0.725, 0.823] | 0.958 [0.932, 0.981] | 0.781 [0.744, 0.822] | 0.718 [0.687, 0.755] |
| released | 1 | 0.711 [0.685, 0.741] | 0.835 [0.787, 0.884] | 0.893 [0.850, 0.936] | 0.924 [0.873, 0.971] | 0.799 [0.768, 0.831] | 0.605 [0.582, 0.639] | 0.675 [0.620, 0.736] | 0.921 [0.889, 0.952] | 0.701 [0.655, 0.751] | 0.633 [0.605, 0.667] |

## Secondary, unpaired: AUC against all faithful summaries

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPWF | 1 | 0.850 | 0.951 | 0.964 | 0.980 | 0.908 | 0.777 | 0.839 | 0.965 | 0.851 | 0.800 |
| SPW | 1 | 0.786 | 0.899 | 0.946 | 0.959 | 0.861 | 0.703 | 0.745 | 0.940 | 0.782 | 0.719 |
| released | 1 | 0.727 | 0.834 | 0.900 | 0.921 | 0.806 | 0.658 | 0.607 | 0.930 | 0.699 | 0.638 |

## Secondary, unpaired: flagged at 5% false alarms

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CPWF | 1 | 0.614 | 0.855 | 0.910 | 0.965 | 0.762 | 0.429 | 0.570 | 0.918 | 0.614 | 0.482 |
| SPW | 1 | 0.461 | 0.670 | 0.875 | 0.870 | 0.633 | 0.247 | 0.329 | 0.879 | 0.419 | 0.278 |
| released | 1 | 0.444 | 0.640 | 0.800 | 0.845 | 0.603 | 0.236 | 0.297 | 0.868 | 0.377 | 0.259 |

## Sanity checks per model

| run | seed | AUC on the Hebrew-article part of the released test split | share of score variance explained by the article alone |
|---|---|---|---|
| CPWF | 42 | nan | 0.157 |
| SPW | 42 | nan | 0.194 |
| released | 0 | nan | 0.263 |

## Planned comparisons (difference between two runs)

| comparison | group | difference in primary measure | 95% interval | paired-AUC difference | 95% interval | seeds |
|---|---|---|---|---|---|---|
| CPWF minus released | all_no_negation | +0.336 | [+0.253, +0.413] | +0.136 | [+0.095, +0.178] | 1 vs 1 |
| CPWF minus released | k1_no_negation | +0.341 | [+0.278, +0.401] | +0.148 | [+0.118, +0.179] | 1 vs 1 |
| CPWF minus released | hebrew_specific | +0.309 | [+0.247, +0.374] | +0.143 | [+0.107, +0.174] | 1 vs 1 |
| CPWF minus released | all | +0.226 | [+0.167, +0.282] | +0.109 | [+0.082, +0.135] | 1 vs 1 |
| SPW minus released | all_no_negation | +0.302 | [+0.204, +0.387] | +0.080 | [+0.040, +0.125] | 1 vs 1 |
| SPW minus released | k1_no_negation | +0.319 | [+0.251, +0.383] | +0.085 | [+0.048, +0.122] | 1 vs 1 |
| SPW minus released | hebrew_specific | +0.313 | [+0.244, +0.382] | +0.080 | [+0.044, +0.113] | 1 vs 1 |
| SPW minus released | all | +0.178 | [+0.094, +0.253] | +0.071 | [+0.044, +0.099] | 1 vs 1 |

## Stage 1 (B1 seed 42)

Not evaluated yet (needs the stage-1 model and the released verifier in results/scores).
