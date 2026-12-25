# retrain_v2: results on held-out articles

Evaluation file: `eval_balanced_heldout.csv`: 105 faithful summaries; pairs per group: k1 599, k2 200, k3 200, k4 200, all 1199, hebrew_specific 259, generic 158, negation 182, all_no_negation 673, k1_no_negation 417.
Mean over seeds; 95% interval over articles in brackets; range over seeds in parentheses.

## Primary: copy scored lower than its own original by more than 0.05 (share of pairs)

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 2 | 0.582 [0.521, 0.639] (0.573-0.591) | 0.818 [0.742, 0.887] (0.805-0.830) | 0.853 [0.755, 0.931] (0.850-0.855) | 0.925 [0.864, 0.977] (0.900-0.950) | 0.724 [0.661, 0.779] (0.722-0.725) | 0.388 [0.315, 0.465] (0.359-0.417) | 0.576 [0.487, 0.668] (0.563-0.589) | 0.863 [0.775, 0.939] (0.841-0.885) | 0.574 [0.498, 0.649] (0.560-0.587) | 0.459 [0.396, 0.526] (0.436-0.482) |
| released | 1 | 0.332 [0.283, 0.383] | 0.560 [0.457, 0.657] | 0.735 [0.652, 0.815] | 0.790 [0.694, 0.880] | 0.514 [0.455, 0.572] | 0.093 [0.058, 0.130] | 0.171 [0.094, 0.255] | 0.813 [0.753, 0.872] | 0.247 [0.177, 0.317] | 0.122 [0.084, 0.164] |

## Paired AUC, originals against their copies

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 2 | 0.827 [0.802, 0.854] (0.822-0.832) | 0.942 [0.909, 0.970] (0.940-0.944) | 0.961 [0.939, 0.983] (0.959-0.963) | 0.990 [0.979, 0.998] (0.990-0.991) | 0.897 [0.877, 0.918] (0.894-0.901) | 0.719 [0.684, 0.760] (0.711-0.727) | 0.822 [0.780, 0.870] (0.818-0.826) | 0.972 [0.953, 0.988] (0.972-0.972) | 0.816 [0.781, 0.853] (0.809-0.823) | 0.759 [0.730, 0.793] (0.751-0.768) |
| released | 1 | 0.711 [0.685, 0.741] | 0.835 [0.787, 0.884] | 0.893 [0.850, 0.936] | 0.924 [0.873, 0.971] | 0.799 [0.768, 0.831] | 0.605 [0.582, 0.639] | 0.675 [0.620, 0.736] | 0.921 [0.889, 0.952] | 0.701 [0.655, 0.751] | 0.633 [0.605, 0.667] |

## Secondary, unpaired: AUC against all faithful summaries

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 2 | 0.839 (0.835-0.844) | 0.945 (0.944-0.946) | 0.962 (0.960-0.963) | 0.983 (0.982-0.985) | 0.901 (0.899-0.904) | 0.762 (0.745-0.779) | 0.821 (0.810-0.831) | 0.965 (0.964-0.967) | 0.839 (0.835-0.844) | 0.784 (0.778-0.791) |
| released | 1 | 0.727 | 0.834 | 0.900 | 0.921 | 0.806 | 0.658 | 0.607 | 0.930 | 0.699 | 0.638 |

## Secondary, unpaired: flagged at 5% false alarms

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PWF | 2 | 0.588 (0.588-0.589) | 0.843 (0.840-0.845) | 0.905 (0.900-0.910) | 0.960 (0.960-0.960) | 0.746 (0.745-0.746) | 0.373 (0.367-0.378) | 0.554 (0.538-0.570) | 0.926 (0.923-0.929) | 0.578 (0.575-0.581) | 0.441 (0.439-0.444) |
| released | 1 | 0.444 | 0.640 | 0.800 | 0.845 | 0.603 | 0.236 | 0.297 | 0.868 | 0.377 | 0.259 |

## Sanity checks per model

| run | seed | AUC on the Hebrew-article part of the released test split | share of score variance explained by the article alone |
|---|---|---|---|
| PWF | 13 | nan | 0.162 |
| PWF | 42 | nan | 0.160 |
| released | 0 | nan | 0.263 |

## Planned comparisons (difference between two runs)

| comparison | group | difference in primary measure | 95% interval | paired-AUC difference | 95% interval | seeds |
|---|---|---|---|---|---|---|
| PWF minus released | all_no_negation | +0.327 | [+0.245, +0.405] | +0.115 | [+0.080, +0.153] | 2 vs 1 |
| PWF minus released | k1_no_negation | +0.337 | [+0.279, +0.393] | +0.127 | [+0.099, +0.156] | 2 vs 1 |
| PWF minus released | hebrew_specific | +0.295 | [+0.234, +0.357] | +0.114 | [+0.080, +0.145] | 2 vs 1 |
| PWF minus released | all | +0.210 | [+0.146, +0.272] | +0.098 | [+0.072, +0.124] | 2 vs 1 |

## Stage 1 (B1 seed 42)

Not evaluated yet (needs the stage-1 model and the released verifier in results/scores).
