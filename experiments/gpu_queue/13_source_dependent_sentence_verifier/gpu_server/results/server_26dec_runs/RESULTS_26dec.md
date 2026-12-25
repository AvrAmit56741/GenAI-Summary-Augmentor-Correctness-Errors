| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 seeds | 0.90-0.91 | 45 / 32 | 0.61 | 65% | 34% | 51 / 31 | 39 / 34 | 36 / 25 | 0.57 |
| clean_robust_a | 3 seeds | 0.90-0.91 | 46 / 27 | 0.62 | 67% | 36% | 51 / 25 | 40 / 30 | 38 / 28 | 0.57 |
| clean_robust_b | 3 seeds | 0.89-0.91 | 45 / 28 | 0.62 | 68% | 34% | 47 / 26 | 42 / 30 | 38 / 27 | 0.57 |
| clean_robust | 3 seeds | 0.90-0.91 | 46 / 34 | 0.61 | 63% | 33% | 50 / 33 | 42 / 35 | 40 / 27 | 0.57 |
| clean_swap | 3 seeds | 0.89-0.90 | 47 / 34 | 0.61 | 60% | 34% | 53 / 34 | 41 / 33 | 41 / 30 | 0.57 |
| clean_two_row | 3 seeds | 0.83-0.84 | 45 / 31 | 0.61 | 70% | 35% | 49 / 29 | 41 / 33 | 39 / 27 | 0.58 |
| clean_without_gender | 3 seeds | 0.88-0.89 | 37 / 21 | 0.60 | 67% | 34% | 42 / 21 | 32 / 22 | 32 / 23 | 0.55 |
| clean_without_root | 3 seeds | 0.89-0.90 | 34 / 24 | 0.61 | 68% | 27% | 37 / 23 | 32 / 24 | 32 / 23 | 0.55 |
| clean_without_tense | 3 seeds | 0.88-0.90 | 39 / 25 | 0.61 | 69% | 34% | 41 / 22 | 36 / 27 | 34 / 24 | 0.57 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj | 0.96 | 0.84 | 0.60 | 45 / 32 | 0.61 | 63% |
| clean_robust_a | 0.95 | 0.85 | 0.60 | 46 / 27 | 0.63 | 71% |
| clean_robust_b | 0.95 | 0.84 | 0.60 | 45 / 28 | 0.63 | 67% |
| clean_robust | 0.95 | 0.84 | 0.59 | 51 / 34 | 0.62 | 64% |
| clean_swap | 0.94 | 0.82 | 0.60 | 48 / 34 | 0.61 | 63% |
| clean_two_row | 0.90 | 0.76 | 0.61 | 46 / 31 | 0.61 | 68% |
| clean_without_gender | 0.94 | 0.82 | 0.60 | 35 / 21 | 0.60 | 67% |
| clean_without_root | 0.95 | 0.82 | 0.59 | 38 / 24 | 0.61 | 71% |
| clean_without_tense | 0.94 | 0.82 | 0.60 | 39 / 25 | 0.62 | 71% |

Controls (means over the runs of an arm; for fold arms the real pairs include the training folds, so read them on the seed arms). Name, number and negation edits cannot break agreement in the edited evidence. Same evidence: the erroneous and the corrected sentence are both scored against the evidence of the corrected one.

Seed arms pool their seeds (rates are means over seeds). Fold arms use, for each item, the model that did not train on its article.
Err flagged when 20% of corr are: the threshold is moved so that every row flags 20% of the corrected sentences, which makes models with different score scales comparable (the 0.5 threshold does not, especially for the untrained baselines).
Pairs: 92 sentence pairs of 88 real errors, flagged = P(supported) < 0.5. Sentences: recorded-error sentences against the other sentences of the same real summaries (before screening).
The split into families is the authors' own reading and has no human check.

One wrong word in a faithful sentence: share (%) of the edited / the faithful sentences flagged, by kind of edit (means over runs).

| Arm | All | AUC | Edited below faithful | construct | definiteness | entity | gender | letter_swap | number_digit | prefix | pronoun_suffix | root_pattern | tense |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 68 / 16 | 0.82 | 89% | 47 / 33 | 40 / 28 | 81 / 9 | 77 / 10 | 81 / 18 | 86 / 10 | 36 / 24 | 76 / 20 | 63 / 9 | 70 / 17 |
| clean_robust_a | 69 / 21 | 0.82 | 89% | 47 / 40 | 45 / 32 | 78 / 17 | 68 / 13 | 85 / 21 | 88 / 14 | 40 / 31 | 74 / 20 | 64 / 15 | 80 / 26 |
| clean_robust_b | 71 / 18 | 0.83 | 87% | 47 / 40 | 52 / 31 | 83 / 12 | 72 / 9 | 85 / 21 | 88 / 12 | 42 / 22 | 76 / 20 | 59 / 8 | 80 / 24 |
| clean_robust | 70 / 17 | 0.83 | 87% | 47 / 47 | 45 / 29 | 81 / 10 | 78 / 9 | 90 / 14 | 88 / 12 | 40 / 27 | 72 / 20 | 59 / 11 | 80 / 19 |
| clean_swap | 73 / 22 | 0.82 | 89% | 40 / 33 | 53 / 39 | 81 / 19 | 80 / 13 | 85 / 24 | 88 / 14 | 42 / 29 | 81 / 30 | 65 / 9 | 85 / 20 |
| clean_two_row | 71 / 16 | 0.85 | 92% | 53 / 27 | 35 / 19 | 75 / 19 | 81 / 9 | 82 / 11 | 86 / 12 | 31 / 18 | 81 / 20 | 67 / 8 | 98 / 26 |
| clean_without_gender | 64 / 17 | 0.80 | 84% | 33 / 33 | 43 / 29 | 81 / 10 | 57 / 16 | 79 / 14 | 86 / 11 | 38 / 20 | 59 / 22 | 56 / 7 | 78 / 20 |
| clean_without_root | 64 / 16 | 0.81 | 88% | 40 / 27 | 49 / 36 | 77 / 12 | 75 / 12 | 51 / 6 | 86 / 12 | 38 / 24 | 78 / 13 | 51 / 12 | 76 / 20 |
| clean_without_tense | 61 / 15 | 0.77 | 87% | 27 / 33 | 47 / 29 | 77 / 7 | 68 / 13 | 75 / 7 | 86 / 11 | 38 / 20 | 76 / 22 | 55 / 11 | 19 / 17 |

Role swap (48 hand-written items: both passages hold the same words, only who-did-what differs). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | agent_patient | direction_prefix | gender_pronoun | negation | number | tense |
|---|---|---|---|---|---|---|---|
| clean_cj | 0.72 / 57 | 0.66 / 29 | 0.96 / 92 | 0.55 / 17 | 0.96 / 96 | 0.97 / 100 | 0.72 / 8 |
| clean_robust_a | 0.88 / 90 | 0.94 / 75 | 0.83 / 75 | 0.82 / 88 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_robust_b | 0.93 / 96 | 0.91 / 79 | 0.98 / 96 | 0.93 / 100 | 1.00 / 100 | 1.00 / 100 | 0.99 / 100 |
| clean_robust | 0.94 / 98 | 0.96 / 88 | 1.00 / 100 | 0.92 / 100 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_swap | 0.88 / 90 | 0.90 / 83 | 0.95 / 92 | 0.76 / 67 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_two_row | 0.62 / 42 | 0.65 / 42 | 0.84 / 79 | 0.54 / 4 | 0.74 / 46 | 0.74 / 79 | 0.65 / 4 |
| clean_without_gender | 0.67 / 47 | 0.58 / 21 | 0.91 / 92 | 0.55 / 33 | 0.86 / 62 | 0.84 / 71 | 0.68 / 0 |
| clean_without_root | 0.64 / 49 | 0.72 / 54 | 0.85 / 83 | 0.58 / 25 | 0.70 / 38 | 0.80 / 79 | 0.75 / 17 |
| clean_without_tense | 0.67 / 47 | 0.65 / 46 | 0.91 / 83 | 0.56 / 17 | 0.80 / 58 | 0.79 / 67 | 0.66 / 12 |

Two sources on REAL errors (the evidence edited to state the erroneous sentence; means over runs).

| Arm | Items | Two-sources AUC | Preference reverses | All four rows right |
|---|---|---|---|---|
| clean_cj | 15 | 0.69 | 73% | 18% |
| clean_robust_a | 15 | 0.70 | 69% | 13% |
| clean_robust_b | 15 | 0.73 | 69% | 24% |
| clean_robust | 15 | 0.69 | 78% | 18% |
| clean_swap | 15 | 0.70 | 67% | 18% |
| clean_two_row | 15 | 0.64 | 44% | 2% |
| clean_without_gender | 15 | 0.71 | 76% | 11% |
| clean_without_root | 15 | 0.67 | 73% | 11% |
| clean_without_tense | 15 | 0.71 | 71% | 16% |

Misleading overlap (48 hand-written items: the evidence says the fact in other words, and a distractor holds the word of the unsupported sentence, so word matching favours the wrong one). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | gender | negation | number | tense |
|---|---|---|---|---|---|
| clean_cj | 0.66 / 45 | 0.93 / 83 | 0.42 / 0 | 0.94 / 92 | 0.43 / 6 |
| clean_robust_a | 0.84 / 62 | 0.99 / 100 | 0.51 / 8 | 1.00 / 100 | 0.71 / 42 |
| clean_robust_b | 0.98 / 98 | 0.97 / 94 | 0.98 / 97 | 1.00 / 100 | 1.00 / 100 |
| clean_robust | 0.99 / 97 | 1.00 / 100 | 0.99 / 97 | 1.00 / 100 | 0.93 / 89 |
| clean_swap | 0.83 / 65 | 0.97 / 92 | 0.50 / 8 | 1.00 / 100 | 0.80 / 58 |
| clean_two_row | 0.57 / 33 | 0.97 / 97 | 0.35 / 0 | 0.52 / 31 | 0.44 / 3 |
| clean_without_gender | 0.61 / 42 | 0.81 / 75 | 0.33 / 0 | 0.86 / 89 | 0.47 / 6 |
| clean_without_root | 0.59 / 44 | 0.91 / 86 | 0.29 / 0 | 0.77 / 89 | 0.40 / 0 |
| clean_without_tense | 0.60 / 60 | 0.90 / 92 | 0.26 / 6 | 0.87 / 94 | 0.58 / 50 |

Second real-pair test (87 pairs from all 15 LLMs, 42 from the newer ones; corrections accepted by two blinded LLM judges). Means over runs.

| Arm | AUC | Erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC newer LLMs | AUC older LLMs |
|---|---|---|---|---|---|---|
| clean_cj | 0.593 | 36% / 23% | 63% | 23% | 0.63 | 0.56 |
| clean_robust_a | 0.598 | 37% / 24% | 62% | 23% | 0.64 | 0.56 |
| clean_robust_b | 0.599 | 36% / 22% | 64% | 24% | 0.64 | 0.57 |
| clean_robust | 0.593 | 39% / 25% | 63% | 21% | 0.64 | 0.55 |
| clean_swap | 0.593 | 38% / 26% | 66% | 23% | 0.62 | 0.57 |
| clean_two_row | 0.611 | 35% / 21% | 65% | 21% | 0.66 | 0.57 |
| clean_without_gender | 0.579 | 33% / 21% | 62% | 18% | 0.61 | 0.55 |
| clean_without_root | 0.570 | 32% / 20% | 56% | 20% | 0.61 | 0.53 |
| clean_without_tense | 0.589 | 35% / 23% | 62% | 22% | 0.63 | 0.55 |

Selected real pairs (81 errors, 28 from the newer LLMs, chosen by reading without model scores: clear factual error of an injected family, no typos or weak differences, at most two per article). Scores are means over the seeds of an arm; the interval is a bootstrap over pairs.

| Arm | Runs | AUC, all 175 errors | AUC, selected | Selected: erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC selected, newer LLMs | AUC selected, older LLMs | AUC, not selected |
|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 | 0.606 | 0.636 [0.57, 0.70] | 44% / 28% | 60% | 30% | 0.66 | 0.63 | 0.58 |
| clean_robust_a | 3 | 0.613 | 0.640 [0.58, 0.71] | 44% / 22% | 66% | 35% | 0.65 | 0.64 | 0.59 |
| clean_robust_b | 3 | 0.612 | 0.649 [0.59, 0.71] | 41% / 26% | 66% | 37% | 0.64 | 0.65 | 0.58 |
| clean_robust | 3 | 0.608 | 0.635 [0.57, 0.70] | 46% / 28% | 60% | 32% | 0.65 | 0.63 | 0.59 |
| clean_swap | 3 | 0.609 | 0.639 [0.57, 0.70] | 46% / 27% | 63% | 33% | 0.67 | 0.63 | 0.58 |
| clean_two_row | 3 | 0.617 | 0.640 [0.58, 0.71] | 37% / 23% | 63% | 29% | 0.68 | 0.62 | 0.60 |
| clean_without_gender | 3 | 0.599 | 0.626 [0.57, 0.69] | 39% / 22% | 65% | 33% | 0.63 | 0.62 | 0.57 |
| clean_without_root | 3 | 0.597 | 0.630 [0.56, 0.69] | 35% / 21% | 60% | 33% | 0.63 | 0.63 | 0.57 |
| clean_without_tense | 3 | 0.603 | 0.626 [0.56, 0.69] | 39% / 23% | 65% | 32% | 0.65 | 0.61 | 0.58 |
