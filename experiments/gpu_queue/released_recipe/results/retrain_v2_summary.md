# retrain_v2: results on held-out articles

Evaluation file: `eval_balanced_heldout.csv`: 105 faithful summaries; pairs per group: k1 599, k2 200, k3 200, k4 200, all 1199, hebrew_specific 259, generic 158, negation 182, all_no_negation 673, k1_no_negation 417.
Mean over seeds; 95% interval over articles in brackets; range over seeds in parentheses.

## Primary: copy scored lower than its own original by more than 0.05 (share of pairs)

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CJ | 1 | 0.427 [0.373, 0.481] | 0.650 [0.557, 0.733] | 0.785 [0.708, 0.853] | 0.885 [0.824, 0.942] | 0.601 [0.546, 0.651] | 0.208 [0.157, 0.259] | 0.278 [0.205, 0.359] | 0.868 [0.798, 0.925] | 0.360 [0.296, 0.421] | 0.235 [0.192, 0.281] |
| released | 1 | 0.332 [0.283, 0.383] | 0.560 [0.457, 0.657] | 0.735 [0.652, 0.815] | 0.790 [0.694, 0.880] | 0.514 [0.455, 0.572] | 0.093 [0.058, 0.130] | 0.171 [0.094, 0.255] | 0.813 [0.753, 0.872] | 0.247 [0.177, 0.317] | 0.122 [0.084, 0.164] |

## Paired AUC, originals against their copies

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CJ | 1 | 0.730 [0.707, 0.758] | 0.853 [0.804, 0.899] | 0.921 [0.888, 0.954] | 0.955 [0.926, 0.981] | 0.823 [0.798, 0.850] | 0.621 [0.599, 0.651] | 0.702 [0.654, 0.754] | 0.950 [0.922, 0.975] | 0.734 [0.693, 0.776] | 0.654 [0.629, 0.684] |
| released | 1 | 0.711 [0.685, 0.741] | 0.835 [0.787, 0.884] | 0.893 [0.850, 0.936] | 0.924 [0.873, 0.971] | 0.799 [0.768, 0.831] | 0.605 [0.582, 0.639] | 0.675 [0.620, 0.736] | 0.921 [0.889, 0.952] | 0.701 [0.655, 0.751] | 0.633 [0.605, 0.667] |

## Secondary, unpaired: AUC against all faithful summaries

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CJ | 1 | 0.753 | 0.856 | 0.924 | 0.952 | 0.832 | 0.670 | 0.651 | 0.959 | 0.720 | 0.662 |
| released | 1 | 0.727 | 0.834 | 0.900 | 0.921 | 0.806 | 0.658 | 0.607 | 0.930 | 0.699 | 0.638 |

## Secondary, unpaired: flagged at 5% false alarms

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CJ | 1 | 0.442 | 0.640 | 0.770 | 0.875 | 0.602 | 0.224 | 0.278 | 0.896 | 0.348 | 0.245 |
| released | 1 | 0.444 | 0.640 | 0.800 | 0.845 | 0.603 | 0.236 | 0.297 | 0.868 | 0.377 | 0.259 |

## Sanity checks per model

| run | seed | AUC on the Hebrew-article part of the released test split | share of score variance explained by the article alone |
|---|---|---|---|
| CJ | 42 | 0.997 | 0.262 |
| released | 0 | nan | 0.263 |

## Planned comparisons (difference between two runs)

| comparison | group | difference in primary measure | 95% interval | paired-AUC difference | 95% interval | seeds |
|---|---|---|---|---|---|---|
| CJ minus released | all_no_negation | +0.113 | [+0.066, +0.162] | +0.033 | [+0.003, +0.062] | 1 vs 1 |
| CJ minus released | k1_no_negation | +0.113 | [+0.075, +0.155] | +0.021 | [-0.007, +0.049] | 1 vs 1 |
| CJ minus released | hebrew_specific | +0.116 | [+0.074, +0.158] | +0.016 | [-0.010, +0.045] | 1 vs 1 |
| CJ minus released | all | +0.087 | [+0.053, +0.119] | +0.024 | [+0.004, +0.042] | 1 vs 1 |

## Stage 1 (B1 seed 42)

Not evaluated yet (needs the stage-1 model and the released verifier in results/scores).
