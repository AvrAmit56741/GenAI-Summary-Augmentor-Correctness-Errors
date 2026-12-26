# Acceptance tests

Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.
A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).

| Test | Target | released | CI (3) | CJ (3) | CN (1) |
|---|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 pass | 0.996 (0.995-0.998) pass | 0.997 (0.996-0.998) pass | 0.597 fail |
| Benchmark AUC, Natural | at least 0.98 | 0.995 pass | 0.727 (0.682-0.752) fail | 0.995 (0.995-0.995) pass | 0.996 pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.200 (0.164-0.243) fail | 0.214 (0.192-0.229) fail | 0.036 fail |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.555 (0.549-0.559) fail | 0.566 (0.559-0.579) fail | 0.509 fail |
| Injected AUC with the wrong article (600 pairs) | near 0.5 | 0.960 | 0.970 (0.954-0.980) | 0.974 (0.964-0.984) | 0.508 |
| Injected AUC with no article (600 pairs) | reported | 0.946 | 0.986 (0.983-0.991) | 0.969 (0.965-0.977) | 0.604 |
| Real erroneous summaries flagged, all 333 | reported | 0.075 | 0.055 (0.042-0.066) | 0.113 (0.060-0.198) | 0.643 |
| Real erroneous summaries flagged, newer models (68) | reported | 0.015 | 0.044 (0.015-0.059) | 0.093 (0.029-0.206) | 0.750 |
| False alarms on faithful Injected summaries (threshold 0.5) | at most 0.05 | 0.005 pass | 0.006 (0.002-0.009) pass | 0.030 (0.008-0.058) pass | 0.609 fail |
| Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05 | above the released model | 0.514 | 0.526 (0.524-0.527) | 0.554 (0.495-0.601) | 0.046 |
|   one error | reported | 0.332 | 0.354 (0.352-0.357) | 0.380 (0.324-0.427) | 0.020 |
|   two errors | reported | 0.560 | 0.562 (0.545-0.575) | 0.600 (0.545-0.650) | 0.040 |
|   three errors | reported | 0.735 | 0.738 (0.725-0.750) | 0.743 (0.670-0.785) | 0.090 |
|   four errors | reported | 0.790 | 0.790 (0.785-0.800) | 0.843 (0.785-0.885) | 0.085 |
|   one error, Hebrew-specific families | reported | 0.093 | 0.108 (0.104-0.116) | 0.133 (0.081-0.208) | 0.012 |
|   paired AUC, 1-4 errors | reported | 0.799 | 0.813 (0.807-0.822) | 0.816 (0.793-0.833) | 0.510 |
