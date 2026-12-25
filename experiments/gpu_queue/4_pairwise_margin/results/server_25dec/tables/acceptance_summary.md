# Acceptance tests

Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.
A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).

| Test | Target | released | PWF (2) |
|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 pass | 0.999 (0.999-0.999) pass |
| Benchmark AUC, Natural | at least 0.98 | 0.995 pass | 0.996 (0.996-0.996) pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.540 (0.538-0.541) pass |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.626 (0.621-0.631) fail |
| Injected AUC with the wrong article (600 pairs) | near 0.5 | 0.960 | 0.895 (0.859-0.932) |
| Injected AUC with no article (600 pairs) | reported | 0.946 | 0.926 (0.896-0.955) |
| Real erroneous summaries flagged, all 333 | reported | 0.075 | 0.260 (0.228-0.291) |
| Real erroneous summaries flagged, newer models (68) | reported | 0.015 | 0.235 (0.235-0.235) |
| False alarms on faithful Injected summaries (threshold 0.5) | at most 0.05 | 0.005 pass | 0.072 (0.041-0.103) fail |
| Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05 | above the released model | 0.514 | 0.724 (0.722-0.725) |
|   one error | reported | 0.332 | 0.582 (0.573-0.591) |
|   two errors | reported | 0.560 | 0.818 (0.805-0.830) |
|   three errors | reported | 0.735 | 0.853 (0.850-0.855) |
|   four errors | reported | 0.790 | 0.925 (0.900-0.950) |
|   one error, Hebrew-specific families | reported | 0.093 | 0.388 (0.359-0.417) |
|   paired AUC, 1-4 errors | reported | 0.799 | 0.897 (0.894-0.901) |
