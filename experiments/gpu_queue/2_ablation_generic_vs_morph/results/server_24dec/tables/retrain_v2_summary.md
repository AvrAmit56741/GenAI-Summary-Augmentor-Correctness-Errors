# retrain_v2: results on held-out articles

Evaluation file: `eval_balanced_heldout.csv`: 105 faithful summaries; pairs per group: k1 599, k2 200, k3 200, k4 200, all 1199, hebrew_specific 259, generic 158, negation 182, all_no_negation 673, k1_no_negation 417.
Mean over seeds; 95% interval over articles in brackets; range over seeds in parentheses.

## Primary: copy scored lower than its own original by more than 0.05 (share of pairs)

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PA1 | 1 | 0.446 [0.399, 0.496] | 0.680 [0.592, 0.760] | 0.830 [0.756, 0.896] | 0.930 [0.879, 0.973] | 0.630 [0.578, 0.679] | 0.100 [0.069, 0.131] | 0.506 [0.422, 0.594] | 0.885 [0.826, 0.934] | 0.397 [0.319, 0.474] | 0.254 [0.202, 0.308] |
| PA2 | 1 | 0.487 [0.432, 0.543] | 0.740 [0.659, 0.814] | 0.840 [0.761, 0.909] | 0.845 [0.754, 0.924] | 0.648 [0.586, 0.705] | 0.398 [0.315, 0.475] | 0.310 [0.227, 0.390] | 0.769 [0.690, 0.842] | 0.484 [0.406, 0.558] | 0.365 [0.307, 0.424] |
| PA3 | 1 | 0.558 [0.513, 0.605] | 0.795 [0.722, 0.862] | 0.885 [0.825, 0.937] | 0.940 [0.892, 0.980] | 0.716 [0.673, 0.757] | 0.351 [0.287, 0.419] | 0.544 [0.460, 0.637] | 0.863 [0.807, 0.916] | 0.557 [0.488, 0.624] | 0.424 [0.372, 0.481] |
| released | 1 | 0.332 [0.283, 0.383] | 0.560 [0.457, 0.657] | 0.735 [0.652, 0.815] | 0.790 [0.694, 0.880] | 0.514 [0.455, 0.572] | 0.093 [0.058, 0.130] | 0.171 [0.094, 0.255] | 0.813 [0.753, 0.872] | 0.247 [0.177, 0.317] | 0.122 [0.084, 0.164] |

## Paired AUC, originals against their copies

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PA1 | 1 | 0.761 [0.736, 0.789] | 0.888 [0.844, 0.927] | 0.926 [0.888, 0.962] | 0.971 [0.947, 0.990] | 0.845 [0.819, 0.870] | 0.596 [0.571, 0.624] | 0.814 [0.766, 0.869] | 0.958 [0.932, 0.982] | 0.743 [0.701, 0.785] | 0.677 [0.647, 0.712] |
| PA2 | 1 | 0.775 [0.750, 0.804] | 0.889 [0.847, 0.928] | 0.937 [0.902, 0.968] | 0.962 [0.936, 0.985] | 0.856 [0.831, 0.881] | 0.735 [0.695, 0.781] | 0.722 [0.677, 0.772] | 0.904 [0.871, 0.937] | 0.789 [0.750, 0.830] | 0.723 [0.693, 0.760] |
| PA3 | 1 | 0.804 [0.780, 0.830] | 0.922 [0.879, 0.959] | 0.941 [0.906, 0.971] | 0.986 [0.970, 0.998] | 0.880 [0.855, 0.902] | 0.705 [0.661, 0.749] | 0.807 [0.758, 0.856] | 0.951 [0.925, 0.973] | 0.804 [0.763, 0.843] | 0.745 [0.711, 0.779] |
| released | 1 | 0.711 [0.685, 0.740] | 0.835 [0.788, 0.884] | 0.892 [0.850, 0.935] | 0.924 [0.873, 0.971] | 0.799 [0.768, 0.831] | 0.605 [0.582, 0.638] | 0.675 [0.620, 0.736] | 0.921 [0.889, 0.952] | 0.701 [0.655, 0.751] | 0.632 [0.605, 0.667] |

## Secondary, unpaired: AUC against all faithful summaries

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PA1 | 1 | 0.751 | 0.871 | 0.920 | 0.950 | 0.832 | 0.593 | 0.799 | 0.933 | 0.739 | 0.671 |
| PA2 | 1 | 0.792 | 0.892 | 0.930 | 0.949 | 0.858 | 0.781 | 0.688 | 0.897 | 0.801 | 0.746 |
| PA3 | 1 | 0.821 | 0.923 | 0.937 | 0.969 | 0.882 | 0.746 | 0.813 | 0.934 | 0.823 | 0.771 |
| released | 1 | 0.727 | 0.834 | 0.899 | 0.921 | 0.806 | 0.657 | 0.607 | 0.930 | 0.699 | 0.638 |

## Secondary, unpaired: flagged at 5% false alarms

| run | seeds | k1 | k2 | k3 | k4 | all | hebrew_specific | generic | negation | all_no_negation | k1_no_negation |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PA1 | 1 | 0.497 | 0.745 | 0.850 | 0.945 | 0.672 | 0.174 | 0.582 | 0.885 | 0.471 | 0.329 |
| PA2 | 1 | 0.447 | 0.685 | 0.825 | 0.840 | 0.616 | 0.390 | 0.234 | 0.714 | 0.455 | 0.331 |
| PA3 | 1 | 0.564 | 0.795 | 0.900 | 0.935 | 0.721 | 0.363 | 0.557 | 0.857 | 0.569 | 0.436 |
| released | 1 | 0.444 | 0.640 | 0.800 | 0.845 | 0.603 | 0.236 | 0.297 | 0.868 | 0.377 | 0.259 |

## Sanity checks per model

| run | seed | AUC on the Hebrew-article part of the released test split | share of score variance explained by the article alone |
|---|---|---|---|
| PA1 | 42 | nan | 0.200 |
| PA2 | 42 | nan | 0.226 |
| PA3 | 42 | nan | 0.175 |
| released | 0 | nan | 0.263 |

## Planned comparisons (difference between two runs)

| comparison | group | difference in primary measure | 95% interval | paired-AUC difference | 95% interval | seeds |
|---|---|---|---|---|---|---|
| PA2 minus PA1 | hebrew_specific | +0.297 | [+0.219, +0.373] | +0.138 | [+0.096, +0.183] | 1 vs 1 |
| PA2 minus PA1 | generic | -0.196 | [-0.288, -0.120] | -0.092 | [-0.143, -0.047] | 1 vs 1 |
| PA2 minus PA1 | all_no_negation | +0.088 | [+0.017, +0.166] | +0.046 | [+0.008, +0.084] | 1 vs 1 |
| PA2 minus PA1 | k1_no_negation | +0.110 | [+0.046, +0.180] | +0.046 | [+0.007, +0.086] | 1 vs 1 |
| PA3 minus PA1 | hebrew_specific | +0.251 | [+0.194, +0.310] | +0.108 | [+0.073, +0.141] | 1 vs 1 |
| PA3 minus PA1 | generic | +0.038 | [-0.007, +0.099] | -0.007 | [-0.056, +0.041] | 1 vs 1 |
| PA3 minus PA1 | all_no_negation | +0.160 | [+0.108, +0.219] | +0.061 | [+0.027, +0.094] | 1 vs 1 |
| PA3 minus PA1 | k1_no_negation | +0.170 | [+0.122, +0.221] | +0.068 | [+0.034, +0.101] | 1 vs 1 |
| PA3 minus PA2 | hebrew_specific | -0.046 | [-0.125, +0.047] | -0.030 | [-0.075, +0.009] | 1 vs 1 |
| PA3 minus PA2 | generic | +0.234 | [+0.143, +0.347] | +0.085 | [+0.044, +0.132] | 1 vs 1 |
| PA3 minus PA2 | all_no_negation | +0.073 | [+0.002, +0.151] | +0.014 | [-0.020, +0.051] | 1 vs 1 |
| PA3 minus PA2 | k1_no_negation | +0.060 | [-0.005, +0.131] | +0.021 | [-0.013, +0.057] | 1 vs 1 |
| PA1 minus released | all_no_negation | +0.150 | [+0.099, +0.206] | +0.042 | [+0.003, +0.080] | 1 vs 1 |
| PA1 minus released | k1_no_negation | +0.132 | [+0.088, +0.180] | +0.045 | [+0.016, +0.071] | 1 vs 1 |
| PA1 minus released | hebrew_specific | +0.008 | [-0.022, +0.039] | -0.008 | [-0.031, +0.009] | 1 vs 1 |
| PA1 minus released | all | +0.116 | [+0.078, +0.157] | +0.046 | [+0.021, +0.071] | 1 vs 1 |
| PA2 minus released | all_no_negation | +0.238 | [+0.168, +0.306] | +0.088 | [+0.051, +0.125] | 1 vs 1 |
| PA2 minus released | k1_no_negation | +0.242 | [+0.177, +0.306] | +0.091 | [+0.058, +0.124] | 1 vs 1 |
| PA2 minus released | hebrew_specific | +0.305 | [+0.214, +0.386] | +0.130 | [+0.086, +0.172] | 1 vs 1 |
| PA2 minus released | all | +0.134 | [+0.086, +0.185] | +0.057 | [+0.029, +0.086] | 1 vs 1 |
| PA3 minus released | all_no_negation | +0.311 | [+0.259, +0.362] | +0.103 | [+0.065, +0.138] | 1 vs 1 |
| PA3 minus released | k1_no_negation | +0.302 | [+0.258, +0.348] | +0.112 | [+0.081, +0.140] | 1 vs 1 |
| PA3 minus released | hebrew_specific | +0.259 | [+0.202, +0.316] | +0.100 | [+0.065, +0.128] | 1 vs 1 |
| PA3 minus released | all | +0.202 | [+0.161, +0.243] | +0.081 | [+0.053, +0.105] | 1 vs 1 |

## Stage 1 (B1 seed 42)

Not evaluated yet (needs the stage-1 model and the released verifier in results/scores).
