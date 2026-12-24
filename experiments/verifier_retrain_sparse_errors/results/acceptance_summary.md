# Acceptance tests

Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.
A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).

| Test | Target | released | R0 (1) | R1 (1) | R2 (3) | R3 (1) |
|---|---|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 pass | 0.997 pass | 0.896 fail | 0.580 (0.568-0.603) fail | 0.581 fail |
| Benchmark AUC, Natural | at least 0.98 | 0.995 pass | 0.995 pass | 0.993 pass | 0.993 (0.992-0.994) pass | 0.994 pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.221 fail | 0.121 fail | 0.333 (0.167-0.500) fail | 0.060 fail |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.568 fail | 0.526 fail | 0.503 (0.501-0.506) fail | 0.500 fail |
| Injected AUC with the wrong article (600 pairs) | near 0.5 | 0.960 | 0.989 | 0.802 | 0.527 (0.503-0.548) | 0.481 |
| Injected AUC with no article (600 pairs) | reported | 0.946 | 0.974 | 0.923 | 0.632 (0.595-0.668) | 0.610 |
| Real erroneous summaries flagged, all 333 | reported | 0.075 | 0.114 | 0.580 | 0.953 (0.898-0.991) | 0.387 |
| Real erroneous summaries flagged, newer models (68) | reported | 0.015 | 0.103 | 0.647 | 0.985 (0.956-1.000) | 0.426 |
| False alarms on faithful Injected summaries (threshold 0.5) | at most 0.05 | 0.005 pass | 0.008 pass | 0.574 fail | 0.981 (0.955-1.000) fail | 0.355 fail |
| Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05 | above the released model | 0.514 | 0.577 | 0.471 | 0.003 (0.000-0.008) | 0.000 |
|   one error | reported | 0.332 | 0.392 | 0.327 | 0.002 (0.000-0.005) | 0.000 |
|   two errors | reported | 0.560 | 0.625 | 0.500 | 0.005 (0.000-0.015) | 0.000 |
|   three errors | reported | 0.735 | 0.775 | 0.605 | 0.002 (0.000-0.005) | 0.000 |
|   four errors | reported | 0.790 | 0.885 | 0.740 | 0.003 (0.000-0.010) | 0.000 |
|   one error, Hebrew-specific families | reported | 0.093 | 0.135 | 0.023 | 0.000 (0.000-0.000) | 0.000 |
|   paired AUC, 1-4 errors | reported | 0.799 | 0.840 | 0.720 | 0.508 (0.505-0.514) | 0.506 |
