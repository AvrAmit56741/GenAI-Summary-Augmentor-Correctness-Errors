| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 seeds | 0.89-0.91 | 41 / 22 | 0.65 | 71% | 41% | 47 / 17 | 34 / 27 | 37 / 27 | 0.56 |
| clean_robust | 3 seeds | 0.89-0.91 | 42 / 22 | 0.64 | 70% | 39% | 50 / 18 | 33 / 26 | 37 / 26 | 0.57 |
| clean_two_row | 3 seeds | 0.84-0.87 | 40 / 21 | 0.64 | 68% | 40% | 49 / 19 | 31 / 23 | 33 / 22 | 0.58 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj | 0.95 | 0.83 | 0.57 | 40 / 22 | 0.63 | 68% |
| clean_robust | 0.96 | 0.84 | 0.56 | 39 / 22 | 0.63 | 70% |
| clean_two_row | 0.92 | 0.77 | 0.58 | 37 / 21 | 0.63 | 65% |

Controls (means over the runs of an arm; for fold arms the real pairs include the training folds, so read them on the seed arms). Name, number and negation edits cannot break agreement in the edited evidence. Same evidence: the erroneous and the corrected sentence are both scored against the evidence of the corrected one.

Seed arms pool their seeds (rates are means over seeds). Fold arms use, for each item, the model that did not train on its article.
Err flagged when 20% of corr are: the threshold is moved so that every row flags 20% of the corrected sentences, which makes models with different score scales comparable (the 0.5 threshold does not, especially for the untrained baselines).
Pairs: 92 sentence pairs of 88 real errors, flagged = P(supported) < 0.5. Sentences: recorded-error sentences against the other sentences of the same real summaries (before screening).
The split into families is the authors' own reading and has no human check.

One wrong word in a faithful sentence: share (%) of the edited / the faithful sentences flagged, by kind of edit (means over runs).

| Arm | All | AUC | Edited below faithful | construct | definiteness | entity | gender | letter_swap | number_digit | prefix | pronoun_suffix | root_pattern | tense |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 68 / 16 | 0.82 | 89% | 40 / 20 | 39 / 23 | 83 / 23 | 77 / 6 | 79 / 17 | 85 / 6 | 40 / 31 | 65 / 20 | 67 / 11 | 80 / 17 |
| clean_robust | 68 / 17 | 0.83 | 90% | 33 / 20 | 41 / 28 | 83 / 22 | 70 / 7 | 83 / 17 | 85 / 4 | 40 / 33 | 69 / 19 | 65 / 9 | 80 / 17 |
| clean_two_row | 68 / 11 | 0.87 | 92% | 13 / 20 | 44 / 17 | 84 / 17 | 78 / 0 | 81 / 11 | 82 / 6 | 13 / 13 | 72 / 17 | 69 / 7 | 85 / 7 |

Role swap (48 hand-written items: both passages hold the same words, only who-did-what differs). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | agent_patient | direction_prefix | gender_pronoun | negation | number | tense |
|---|---|---|---|---|---|---|---|
| clean_cj | 0.66 / 44 | 0.65 / 29 | 0.81 / 67 | 0.50 / 0 | 0.91 / 71 | 0.64 / 62 | 0.74 / 38 |
| clean_robust | 0.93 / 90 | 0.86 / 71 | 0.71 / 67 | 0.93 / 100 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_two_row | 0.54 / 26 | 0.55 / 17 | 0.73 / 54 | 0.55 / 21 | 0.50 / 29 | 0.56 / 29 | 0.61 / 8 |

Two sources on REAL errors (the evidence edited to state the erroneous sentence; means over runs).

| Arm | Items | Two-sources AUC | Preference reverses | All four rows right |
|---|---|---|---|---|
| clean_cj | 20 | 0.74 | 67% | 15% |
| clean_robust | 20 | 0.74 | 68% | 13% |
| clean_two_row | 20 | 0.69 | 43% | 0% |

Misleading overlap (48 hand-written items: the evidence says the fact in other words, and a distractor holds the word of the unsupported sentence, so word matching favours the wrong one). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | gender | negation | number | tense |
|---|---|---|---|---|---|
| clean_cj | 0.52 / 44 | 0.70 / 69 | 0.23 / 0 | 0.81 / 83 | 0.46 / 25 |
| clean_robust | 0.98 / 97 | 1.00 / 100 | 0.95 / 89 | 1.00 / 100 | 0.99 / 100 |
| clean_two_row | 0.56 / 47 | 0.84 / 83 | 0.38 / 6 | 0.61 / 69 | 0.51 / 31 |

Second real-pair test (87 pairs from all 15 LLMs, 42 from the newer ones; corrections accepted by two blinded LLM judges). Means over runs.

| Arm | AUC | Erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC newer LLMs | AUC older LLMs |
|---|---|---|---|---|---|---|
| clean_cj | 0.614 | 38% / 25% | 66% | 26% | 0.65 | 0.59 |
| clean_robust | 0.612 | 38% / 23% | 61% | 26% | 0.66 | 0.57 |
| clean_two_row | 0.623 | 33% / 19% | 68% | 21% | 0.68 | 0.58 |

Selected real pairs (81 errors, 28 from the newer LLMs, chosen by reading without model scores: clear factual error of an injected family, no typos or weak differences, at most two per article). Scores are means over the seeds of an arm; the interval is a bootstrap over pairs.

| Arm | Runs | AUC, all 175 errors | AUC, selected | Selected: erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC selected, newer LLMs | AUC selected, older LLMs | AUC, not selected |
|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 | 0.645 | 0.649 [0.58, 0.71] | 44% / 24% | 68% | 33% | 0.68 | 0.63 | 0.65 |
| clean_robust | 3 | 0.647 | 0.661 [0.59, 0.72] | 40% / 23% | 67% | 39% | 0.69 | 0.64 | 0.64 |
| clean_two_row | 3 | 0.640 | 0.653 [0.59, 0.71] | 38% / 23% | 65% | 26% | 0.72 | 0.62 | 0.63 |
