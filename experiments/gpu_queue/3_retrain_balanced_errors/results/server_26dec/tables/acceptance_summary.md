# Acceptance tests

Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.
A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).

| Test | Target | released | B1 (3) | B2 (1) | R0 (1) | R1 (1) | R2 (3) | R3 (1) | TKPW (1) | TK (1) |
|---|---|---|---|---|---|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 pass | 0.997 (0.997-0.998) pass | 0.997 pass | 0.997 pass | 0.896 fail | 0.580 (0.568-0.603) fail | 0.581 fail | 0.998 pass | 0.998 pass |
| Benchmark AUC, Natural | at least 0.98 | 0.995 pass | 0.995 (0.995-0.996) pass | 0.996 pass | 0.995 pass | 0.993 pass | 0.993 (0.992-0.994) pass | 0.994 pass | 0.995 pass | 0.996 pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 fail | 0.384 (0.338-0.417) fail | 0.392 fail | 0.221 fail | 0.121 fail | 0.333 (0.167-0.500) fail | 0.060 fail | 0.577 pass | 0.659 pass |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 fail | 0.581 (0.570-0.595) fail | 0.580 fail | 0.568 fail | 0.526 fail | 0.503 (0.501-0.506) fail | 0.500 fail | 0.640 fail | 0.649 fail |
| Injected AUC with the wrong article (600 pairs) | near 0.5 | 0.960 | 0.993 (0.991-0.995) | 0.853 | 0.989 | 0.802 | 0.527 (0.503-0.548) | 0.481 | 0.822 | 0.786 |
| Injected AUC with no article (600 pairs) | reported | 0.946 | 0.968 (0.938-0.994) | 0.697 | 0.974 | 0.923 | 0.632 (0.595-0.668) | 0.610 | 0.868 | 0.777 |
| Real erroneous summaries flagged, all 333 | reported | 0.075 | 0.219 (0.126-0.273) | 0.189 | 0.114 | 0.580 | 0.953 (0.898-0.991) | 0.387 | 0.390 | 0.502 |
| Real erroneous summaries flagged, newer models (68) | reported | 0.015 | 0.230 (0.132-0.338) | 0.162 | 0.103 | 0.647 | 0.985 (0.956-1.000) | 0.426 | 0.338 | 0.500 |
| 88 real pairs: erroneous summary scored below its correction by more than 0.05 | reported |  | 0.034 (0.011-0.068) | 0.045 |  |  |  |  | 0.068 | 0.080 |
| 88 real pairs: erroneous summary scored below its correction (any margin) | 0.5 = chance |  | 0.549 (0.500-0.602) | 0.523 |  |  |  |  | 0.602 | 0.466 |
| False alarms on faithful Injected summaries (threshold 0.5) | at most 0.05 | 0.005 pass | 0.088 (0.056-0.121) fail | 0.055 fail | 0.008 pass | 0.574 fail | 0.981 (0.955-1.000) fail | 0.355 fail | 0.163 fail | 0.235 fail |
| Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05 | above the released model | 0.514 | 0.711 (0.672-0.733) | 0.708 | 0.577 | 0.471 | 0.003 (0.000-0.008) | 0.000 | 0.812 | 0.696 |
|   one error | reported | 0.332 | 0.561 (0.516-0.584) | 0.539 | 0.392 | 0.327 | 0.002 (0.000-0.005) | 0.000 | 0.710 | 0.609 |
|   two errors | reported | 0.560 | 0.793 (0.735-0.825) | 0.800 | 0.625 | 0.500 | 0.005 (0.000-0.015) | 0.000 | 0.905 | 0.780 |
|   three errors | reported | 0.735 | 0.865 (0.830-0.885) | 0.895 | 0.775 | 0.605 | 0.002 (0.000-0.005) | 0.000 | 0.895 | 0.770 |
|   four errors | reported | 0.790 | 0.922 (0.905-0.940) | 0.935 | 0.885 | 0.740 | 0.003 (0.000-0.010) | 0.000 | 0.945 | 0.800 |
|   one error, Hebrew-specific families | reported | 0.093 | 0.358 (0.313-0.386) | 0.324 | 0.135 | 0.023 | 0.000 (0.000-0.000) | 0.000 | 0.610 | 0.490 |
|   paired AUC, 1-4 errors | reported | 0.799 | 0.860 (0.851-0.870) | 0.858 | 0.840 | 0.720 | 0.508 (0.505-0.514) | 0.506 | 0.909 | 0.902 |
