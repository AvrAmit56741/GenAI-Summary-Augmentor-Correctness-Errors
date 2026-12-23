# Acceptance tests

Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.
A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).

| Test | Target | released | CJ (1) |
|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 pass | 0.997 pass |
| Benchmark AUC, Natural | at least 0.98 | 0.995 pass | 0.995 pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.229 fail |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.559 fail |
| Injected AUC with the wrong article (600 pairs) | near 0.5 | 0.960 | 0.975 |
| Injected AUC with no article (600 pairs) | reported | 0.946 | 0.977 |
| Real erroneous summaries flagged, all 333 | reported | 0.075 | 0.198 |
| Real erroneous summaries flagged, newer models (68) | reported | 0.015 | 0.206 |
| False alarms on faithful Injected summaries (threshold 0.5) | at most 0.05 | 0.005 pass | 0.058 fail |
| Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05 | above the released model | 0.514 | 0.601 |
|   one error | reported | 0.332 | 0.427 |
|   two errors | reported | 0.560 | 0.650 |
|   three errors | reported | 0.735 | 0.785 |
|   four errors | reported | 0.790 | 0.885 |
|   one error, Hebrew-specific families | reported | 0.093 | 0.208 |
|   paired AUC, 1-4 errors | reported | 0.799 | 0.823 |
