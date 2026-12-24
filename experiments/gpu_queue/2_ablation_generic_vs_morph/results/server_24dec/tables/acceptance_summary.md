# Acceptance tests

Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.
A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).

| Test | Target | released | PA1 (1) | PA2 (1) | PA3 (1) |
|---|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 pass | 0.997 pass | 0.996 pass | 0.999 pass |
| Benchmark AUC, Natural | at least 0.98 | 0.995 pass | 0.993 pass | 0.995 pass | 0.994 pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.230 fail | 0.430 fail | 0.436 fail |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.603 fail | 0.602 fail | 0.630 fail |
| Injected AUC with the wrong article (600 pairs) | near 0.5 | 0.960 | 0.774 | 0.900 | 0.892 |
| Injected AUC with no article (600 pairs) | reported | 0.946 | 0.762 | 0.874 | 0.890 |
| Real erroneous summaries flagged, all 333 | reported | 0.075 | 0.129 | 0.255 | 0.174 |
| Real erroneous summaries flagged, newer models (68) | reported | 0.015 | 0.132 | 0.176 | 0.162 |
| 88 real pairs: erroneous summary scored below its correction by more than 0.05 | reported |  | 0.011 | 0.068 | 0.102 |
| 88 real pairs: erroneous summary scored below its correction (any margin) | 0.5 = chance |  | 0.477 | 0.580 | 0.534 |
| False alarms on faithful Injected summaries (threshold 0.5) | at most 0.05 | 0.005 pass | 0.033 pass | 0.052 fail | 0.038 pass |
| Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05 | above the released model | 0.514 | 0.630 | 0.648 | 0.716 |
|   one error | reported | 0.332 | 0.446 | 0.487 | 0.558 |
|   two errors | reported | 0.560 | 0.680 | 0.740 | 0.795 |
|   three errors | reported | 0.735 | 0.830 | 0.840 | 0.885 |
|   four errors | reported | 0.790 | 0.930 | 0.845 | 0.940 |
|   one error, Hebrew-specific families | reported | 0.093 | 0.100 | 0.398 | 0.351 |
|   paired AUC, 1-4 errors | reported | 0.799 | 0.845 | 0.856 | 0.880 |
