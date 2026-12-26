# Experiment 9: training on real errors, out-of-fold results

88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit 4096.
Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.

| Measure | n | released | INJ seed 13 | INJ seed 42 | INJ seed 7 | RPI seed 13 | RPI seed 42 | RPI seed 7 | RP seed 13 | RP seed 42 | RP seed 7 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pairs: erroneous scored below its correction by more than 0.05 | 88 | 0.011 [0.000, 0.037] | 0.114 [0.043, 0.203] | 0.080 [0.025, 0.138] | 0.068 [0.022, 0.124] | 0.068 [0.022, 0.129] | 0.023 [0.000, 0.057] | 0.080 [0.032, 0.140] | 0.045 [0.011, 0.094] | 0.034 [0.000, 0.074] | 0.034 [0.000, 0.078] |
| pairs: erroneous scored below its correction (any margin) | 88 | 0.625 [0.517, 0.739] | 0.636 [0.533, 0.738] | 0.602 [0.495, 0.700] | 0.580 [0.476, 0.678] | 0.557 [0.438, 0.675] | 0.591 [0.482, 0.699] | 0.545 [0.435, 0.651] | 0.625 [0.516, 0.733] | 0.602 [0.505, 0.693] | 0.557 [0.448, 0.657] |
| pairs: the same with NO article (should stay near the released value) | 88 | 0.000 [0.000, 0.000] | 0.011 [0.000, 0.038] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.034 [0.000, 0.079] | 0.045 [0.011, 0.098] | 0.023 [0.000, 0.060] |
| pairs: erroneous flagged at 0.5 | 88 | 0.068 [0.022, 0.128] | 0.216 [0.118, 0.325] | 0.250 [0.143, 0.365] | 0.261 [0.155, 0.375] | 0.330 [0.221, 0.442] | 0.398 [0.276, 0.522] | 0.398 [0.284, 0.520] | 0.227 [0.126, 0.338] | 0.364 [0.238, 0.494] | 0.250 [0.161, 0.352] |
| pairs: correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 [0.000, 0.150] | 0.091 [0.000, 0.250] | 0.136 [0.000, 0.300] | 0.091 [0.000, 0.250] | 0.227 [0.050, 0.400] | 0.273 [0.100, 0.455] | 0.227 [0.050, 0.400] | 0.136 [0.000, 0.273] | 0.227 [0.050, 0.400] | 0.227 [0.050, 0.400] |
| pairs: correction flagged at the 5% threshold, summaries with no other recorded error | 22 | 0.182 [0.000, 0.364] | 0.091 [0.000, 0.250] | 0.227 [0.077, 0.450] | 0.136 [0.000, 0.300] | 0.273 [0.100, 0.455] | 0.273 [0.100, 0.455] | 0.273 [0.100, 0.455] | 0.227 [0.050, 0.400] | 0.273 [0.100, 0.450] | 0.455 [0.250, 0.636] |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 [0.049, 0.106] | 0.150 [0.110, 0.194] | 0.189 [0.146, 0.235] | 0.168 [0.127, 0.210] | 0.249 [0.198, 0.301] | 0.306 [0.252, 0.361] | 0.255 [0.202, 0.309] | 0.216 [0.173, 0.262] | 0.249 [0.199, 0.302] | 0.231 [0.183, 0.284] |
| real erroneous summaries flagged at 1% false alarms on faithful Injected | 333 | 0.099 [0.067, 0.134] | 0.102 [0.069, 0.137] | 0.138 [0.101, 0.179] | 0.120 [0.084, 0.160] | 0.135 [0.098, 0.176] | 0.144 [0.106, 0.184] | 0.159 [0.119, 0.204] | 0.150 [0.112, 0.188] | 0.177 [0.135, 0.223] | 0.180 [0.137, 0.223] |
| real erroneous summaries flagged at 5% false alarms | 333 | 0.183 [0.137, 0.236] | 0.198 [0.154, 0.247] | 0.258 [0.207, 0.313] | 0.201 [0.157, 0.248] | 0.315 [0.259, 0.371] | 0.318 [0.261, 0.376] | 0.297 [0.243, 0.353] | 0.351 [0.293, 0.409] | 0.351 [0.294, 0.409] | 0.402 [0.341, 0.468] |
| real erroneous summaries flagged at 10% false alarms | 333 | 0.249 [0.193, 0.309] | 0.291 [0.241, 0.347] | 0.336 [0.284, 0.399] | 0.300 [0.248, 0.354] | 0.456 [0.399, 0.516] | 0.468 [0.413, 0.529] | 0.453 [0.398, 0.512] | 0.489 [0.427, 0.550] | 0.520 [0.457, 0.580] | 0.492 [0.429, 0.559] |
| real erroneous summaries flagged at 5% false alarms, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.201 [0.149, 0.254] | 0.250 [0.191, 0.314] | 0.196 [0.144, 0.251] | 0.304 [0.240, 0.373] | 0.324 [0.256, 0.393] | 0.289 [0.221, 0.359] | 0.353 [0.282, 0.426] | 0.348 [0.277, 0.421] | 0.373 [0.296, 0.455] |

Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in 0.477 of 88 pairs (0.5 = chance).

## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)

| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural |
|---|---|---|---|---|
| released | all | 0.005 | 0.995 | 0.996 |
| INJ seed 13 | all | 0.033 | 0.998 | 0.995 |
| INJ seed 42 | all | 0.028 | 0.997 | 0.995 |
| INJ seed 7 | all | 0.036 | 0.999 | 0.995 |
| RPI seed 13 | 0 | 0.039 | 0.999 | 0.995 |
| RPI seed 13 | 1 | 0.039 | 0.998 | 0.996 |
| RPI seed 13 | 2 | 0.049 | 0.998 | 0.996 |
| RPI seed 13 | 3 | 0.020 | 0.999 | 0.996 |
| RPI seed 13 | 4 | 0.036 | 0.997 | 0.996 |
| RPI seed 42 | 0 | 0.047 | 0.998 | 0.995 |
| RPI seed 42 | 1 | 0.042 | 0.998 | 0.996 |
| RPI seed 42 | 2 | 0.049 | 0.998 | 0.995 |
| RPI seed 42 | 3 | 0.045 | 0.998 | 0.996 |
| RPI seed 42 | 4 | 0.052 | 0.997 | 0.994 |
| RPI seed 7 | 0 | 0.038 | 0.998 | 0.996 |
| RPI seed 7 | 1 | 0.034 | 0.996 | 0.995 |
| RPI seed 7 | 2 | 0.039 | 0.999 | 0.997 |
| RPI seed 7 | 3 | 0.038 | 0.997 | 0.995 |
| RPI seed 7 | 4 | 0.058 | 0.996 | 0.995 |
| RP seed 13 | 0 | 0.016 | 0.986 | 0.996 |
| RP seed 13 | 1 | 0.028 | 0.982 | 0.996 |
| RP seed 13 | 2 | 0.008 | 0.988 | 0.995 |
| RP seed 13 | 3 | 0.039 | 0.990 | 0.996 |
| RP seed 13 | 4 | 0.023 | 0.986 | 0.995 |
| RP seed 42 | 0 | 0.030 | 0.984 | 0.996 |
| RP seed 42 | 1 | 0.031 | 0.985 | 0.997 |
| RP seed 42 | 2 | 0.019 | 0.985 | 0.995 |
| RP seed 42 | 3 | 0.033 | 0.983 | 0.995 |
| RP seed 42 | 4 | 0.031 | 0.979 | 0.997 |
| RP seed 7 | 0 | 0.034 | 0.984 | 0.996 |
| RP seed 7 | 1 | 0.030 | 0.984 | 0.996 |
| RP seed 7 | 2 | 0.022 | 0.978 | 0.996 |
| RP seed 7 | 3 | 0.011 | 0.986 | 0.996 |
| RP seed 7 | 4 | 0.019 | 0.986 | 0.996 |

## Paired difference from the released verifier (same pairs; bootstrap over articles)

| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |
|---|---|---|
| INJ seed 13 | +0.102 | [+0.022, +0.193] |
| INJ seed 42 | +0.068 | [+0.011, +0.131] |
| INJ seed 7 | +0.057 | [+0.000, +0.115] |
| RPI seed 13 | +0.057 | [+0.010, +0.118] |
| RPI seed 42 | +0.011 | [-0.024, +0.054] |
| RPI seed 7 | +0.068 | [+0.011, +0.132] |
| RP seed 13 | +0.034 | [+0.000, +0.077] |
| RP seed 42 | +0.023 | [-0.020, +0.067] |
| RP seed 7 | +0.023 | [-0.021, +0.069] |
