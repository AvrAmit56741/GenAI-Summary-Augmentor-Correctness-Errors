AUC between the corrected and the erroneous sentences of the real pairs, by subset. all: 92 pairs, clear factual: 32 pairs, clear factual, covered: 26 pairs, language form, declared family: 16 pairs, typo or garbled: 9 pairs, other (weak or arguable): 35 pairs.

| Arm (runs) | all | clear factual | clear factual, covered | language form, declared family | typo or garbled | other (weak or arguable) |
|---|---|---|---|---|---|---|
| clean_cj (3) | 0.65 [0.60, 0.71] | 0.76 [0.67, 0.86] | 0.81 [0.70, 0.90] | 0.70 [0.58, 0.84] | 0.60 [0.37, 0.83] | 0.54 [0.47, 0.61] |
| clean_robust (3) | 0.64 [0.59, 0.70] | 0.74 [0.65, 0.85] | 0.78 [0.68, 0.88] | 0.68 [0.57, 0.83] | 0.61 [0.38, 0.86] | 0.53 [0.47, 0.60] |
| clean_two_row (3) | 0.64 [0.59, 0.70] | 0.73 [0.63, 0.84] | 0.78 [0.65, 0.89] | 0.68 [0.57, 0.82] | 0.60 [0.33, 0.86] | 0.54 [0.48, 0.62] |

Combinations (rank-averaged scores).

| Combination | all | clear factual | clear factual, covered | language form, declared family | typo or garbled | other (weak or arguable) |
|---|---|---|---|---|---|---|
| clean_cj + clean_robust (1) | 0.67 [0.61, 0.73] | 0.78 [0.69, 0.89] | 0.82 [0.71, 0.92] | 0.70 [0.60, 0.86] | 0.63 [0.33, 0.95] | 0.55 [0.48, 0.64] |
| clean_cj + clean_two_row (1) | 0.66 [0.60, 0.72] | 0.76 [0.65, 0.87] | 0.80 [0.67, 0.91] | 0.71 [0.61, 0.85] | 0.59 [0.30, 0.94] | 0.55 [0.47, 0.64] |
