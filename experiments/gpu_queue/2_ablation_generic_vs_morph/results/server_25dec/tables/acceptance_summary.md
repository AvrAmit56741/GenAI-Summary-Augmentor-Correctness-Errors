# Acceptance tests

Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.
A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).

| Test | Target | released | PA1 (3) | PA2 (3) | PA3 (3) |
|---|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 pass | 0.998 (0.997-0.999) pass | 0.996 (0.996-0.996) pass | 0.999 (0.998-0.999) pass |
| Benchmark AUC, Natural | at least 0.98 | 0.995 pass | 0.994 (0.993-0.995) pass | 0.995 (0.995-0.995) pass | 0.994 (0.994-0.995) pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.263 (0.230-0.290) fail | 0.467 (0.430-0.496) fail | 0.425 (0.416-0.436) fail |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.610 (0.603-0.617) fail | 0.602 (0.595-0.610) fail | 0.626 (0.619-0.630) fail |
| Injected AUC with the wrong article (600 pairs) | near 0.5 | 0.960 | 0.852 (0.774-0.893) | 0.866 (0.817-0.900) | 0.906 (0.888-0.938) |
| Injected AUC with no article (600 pairs) | reported | 0.946 | 0.854 (0.762-0.901) | 0.843 (0.791-0.874) | 0.911 (0.890-0.948) |
| Real erroneous summaries flagged, all 333 | reported | 0.075 | 0.137 (0.126-0.156) | 0.282 (0.255-0.300) | 0.197 (0.168-0.249) |
| Real erroneous summaries flagged, newer models (68) | reported | 0.015 | 0.118 (0.103-0.132) | 0.216 (0.176-0.279) | 0.181 (0.162-0.221) |
| 88 real pairs: erroneous summary scored below its correction by more than 0.05 | reported |  | 0.038 (0.011-0.080) | 0.068 (0.057-0.080) | 0.087 (0.068-0.102) |
| 88 real pairs: erroneous summary scored below its correction (any margin) | 0.5 = chance |  | 0.534 (0.477-0.580) | 0.553 (0.534-0.580) | 0.576 (0.534-0.614) |
| False alarms on faithful Injected summaries (threshold 0.5) | at most 0.05 | 0.005 pass | 0.037 (0.033-0.039) pass | 0.059 (0.052-0.072) fail | 0.038 (0.020-0.055) pass |
| Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05 | above the released model | 0.514 | 0.632 (0.624-0.643) | 0.667 (0.648-0.700) | 0.706 (0.685-0.717) |
|   one error | reported | 0.332 | 0.452 (0.446-0.462) | 0.521 (0.487-0.556) | 0.553 (0.538-0.563) |
|   two errors | reported | 0.560 | 0.700 (0.680-0.730) | 0.743 (0.730-0.760) | 0.785 (0.770-0.795) |
|   three errors | reported | 0.735 | 0.820 (0.815-0.830) | 0.825 (0.785-0.850) | 0.860 (0.820-0.885) |
|   four errors | reported | 0.790 | 0.915 (0.890-0.930) | 0.867 (0.835-0.920) | 0.932 (0.905-0.950) |
|   one error, Hebrew-specific families | reported | 0.093 | 0.113 (0.100-0.120) | 0.427 (0.398-0.467) | 0.353 (0.351-0.355) |
|   paired AUC, 1-4 errors | reported | 0.799 | 0.851 (0.845-0.857) | 0.859 (0.854-0.867) | 0.882 (0.879-0.888) |
