| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 seeds | 0.89-0.91 | 46 / 30 | 0.63 | 63% | 37% | 51 / 28 | 41 / 32 | 40 / 28 | 0.57 |
| clean_fam_both | 3 seeds | 0.88-0.90 | 38 / 23 | 0.62 | 67% | 32% | 42 / 21 | 33 / 26 | 32 / 22 | 0.57 |
| clean_fam_generic | 3 seeds | 0.81-0.83 | 20 / 17 | 0.57 | 58% | 26% | 17 / 12 | 24 / 23 | 18 / 15 | 0.53 |
| clean_fam_generic_two_row | 3 seeds | 0.76-0.82 | 15 / 11 | 0.56 | 64% | 22% | 15 / 8 | 15 / 14 | 16 / 13 | 0.52 |
| clean_fam_hebrew | 3 seeds | 0.84-0.86 | 38 / 27 | 0.60 | 66% | 32% | 41 / 23 | 34 / 32 | 31 / 23 | 0.54 |
| clean_fam_hebrew_two_row | 3 seeds | 0.78-0.81 | 37 / 24 | 0.62 | 71% | 33% | 45 / 22 | 28 / 26 | 29 / 20 | 0.56 |
| clean_swap_a | 3 seeds | 0.88-0.91 | 47 / 32 | 0.62 | 65% | 32% | 50 / 30 | 44 / 33 | 39 / 27 | 0.57 |
| clean_swap_b | 3 seeds | 0.90-0.91 | 45 / 30 | 0.61 | 68% | 33% | 51 / 30 | 39 / 30 | 37 / 25 | 0.57 |
| clean_swap | 3 seeds | 0.89-0.90 | 46 / 32 | 0.61 | 67% | 34% | 48 / 28 | 45 / 35 | 39 / 29 | 0.56 |
| clean_two_row | 3 seeds | 0.83-0.85 | 43 / 29 | 0.61 | 71% | 36% | 49 / 26 | 37 / 32 | 37 / 25 | 0.58 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj | 0.95 | 0.84 | 0.60 | 46 / 30 | 0.63 | 65% |
| clean_fam_both | 0.95 | 0.82 | 0.60 | 38 / 23 | 0.62 | 70% |
| clean_fam_generic | 0.95 | 0.66 | 0.56 | 19 / 17 | 0.57 | 63% |
| clean_fam_generic_two_row | 0.91 | 0.62 | 0.58 | 16 / 11 | 0.56 | 63% |
| clean_fam_hebrew | 0.86 | 0.87 | 0.58 | 39 / 27 | 0.61 | 68% |
| clean_fam_hebrew_two_row | 0.82 | 0.80 | 0.59 | 36 / 24 | 0.61 | 70% |
| clean_swap_a | 0.95 | 0.83 | 0.58 | 48 / 32 | 0.62 | 65% |
| clean_swap_b | 0.96 | 0.83 | 0.59 | 45 / 30 | 0.62 | 68% |
| clean_swap | 0.95 | 0.84 | 0.59 | 47 / 32 | 0.61 | 67% |
| clean_two_row | 0.91 | 0.77 | 0.61 | 43 / 29 | 0.61 | 67% |

Controls (means over the runs of an arm; for fold arms the real pairs include the training folds, so read them on the seed arms). Name, number and negation edits cannot break agreement in the edited evidence. Same evidence: the erroneous and the corrected sentence are both scored against the evidence of the corrected one.

Seed arms pool their seeds (rates are means over seeds). Fold arms use, for each item, the model that did not train on its article.
Err flagged when 20% of corr are: the threshold is moved so that every row flags 20% of the corrected sentences, which makes models with different score scales comparable (the 0.5 threshold does not, especially for the untrained baselines).
Pairs: 92 sentence pairs of 88 real errors, flagged = P(supported) < 0.5. Sentences: recorded-error sentences against the other sentences of the same real summaries (before screening).
The split into families is the authors' own reading and has no human check.

One wrong word in a faithful sentence: share (%) of the edited / the faithful sentences flagged, by kind of edit (means over runs).

| Arm | All | AUC | Edited below faithful | construct | definiteness | entity | gender | letter_swap | number_digit | prefix | pronoun_suffix | root_pattern | tense |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 71 / 19 | 0.83 | 89% | 40 / 27 | 40 / 27 | 83 / 16 | 84 / 7 | 82 / 21 | 88 / 15 | 42 / 24 | 78 / 24 | 61 / 11 | 83 / 26 |
| clean_fam_both | 64 / 14 | 0.82 | 89% | 33 / 20 | 37 / 24 | 80 / 10 | 70 / 10 | 79 / 7 | 86 / 12 | 33 / 20 | 69 / 17 | 45 / 5 | 74 / 22 |
| clean_fam_generic | 29 / 9 | 0.66 | 79% | 7 / 7 | 16 / 16 | 67 / 10 | 13 / 9 | 22 / 4 | 83 / 8 | 11 / 11 | 11 / 7 | 20 / 8 | 6 / 6 |
| clean_fam_generic_two_row | 30 / 6 | 0.67 | 83% | 7 / 7 | 8 / 8 | 67 / 4 | 20 / 7 | 26 / 3 | 83 / 8 | 13 / 13 | 13 / 4 | 24 / 3 | 2 / 2 |
| clean_fam_hebrew | 68 / 12 | 0.85 | 89% | 40 / 20 | 57 / 24 | 68 / 1 | 80 / 7 | 78 / 15 | 78 / 4 | 22 / 13 | 81 / 15 | 67 / 11 | 78 / 15 |
| clean_fam_hebrew_two_row | 63 / 9 | 0.85 | 91% | 27 / 13 | 51 / 17 | 58 / 7 | 72 / 3 | 72 / 11 | 64 / 6 | 11 / 11 | 80 / 11 | 67 / 1 | 93 / 19 |
| clean_swap_a | 70 / 17 | 0.83 | 90% | 53 / 33 | 40 / 27 | 83 / 12 | 78 / 10 | 82 / 14 | 88 / 11 | 29 / 20 | 70 / 24 | 65 / 12 | 91 / 20 |
| clean_swap_b | 66 / 16 | 0.83 | 88% | 40 / 33 | 40 / 28 | 83 / 12 | 75 / 7 | 79 / 14 | 88 / 12 | 33 / 20 | 63 / 20 | 51 / 7 | 85 / 20 |
| clean_swap | 72 / 20 | 0.82 | 89% | 40 / 33 | 47 / 33 | 83 / 17 | 81 / 16 | 89 / 26 | 88 / 12 | 29 / 20 | 72 / 17 | 67 / 16 | 89 / 20 |
| clean_two_row | 67 / 14 | 0.85 | 91% | 27 / 20 | 32 / 17 | 74 / 19 | 84 / 10 | 76 / 10 | 88 / 15 | 18 / 11 | 76 / 15 | 64 / 5 | 94 / 24 |

Role swap (48 hand-written items: both passages hold the same words, only who-did-what differs). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | agent_patient | direction_prefix | gender_pronoun | negation | number | tense |
|---|---|---|---|---|---|---|---|
| clean_cj | 0.69 / 57 | 0.56 / 25 | 0.94 / 88 | 0.54 / 17 | 0.98 / 96 | 0.98 / 100 | 0.74 / 17 |
| clean_fam_both | 0.70 / 58 | 0.81 / 62 | 0.93 / 96 | 0.56 / 21 | 0.87 / 62 | 0.90 / 88 | 0.71 / 21 |
| clean_fam_generic | 0.75 / 67 | 0.76 / 58 | 0.93 / 96 | 0.56 / 33 | 0.97 / 96 | 0.94 / 92 | 0.57 / 25 |
| clean_fam_generic_two_row | 0.61 / 59 | 0.73 / 54 | 0.58 / 58 | 0.57 / 33 | 0.81 / 75 | 0.88 / 83 | 0.61 / 50 |
| clean_fam_hebrew | 0.63 / 50 | 0.49 / 25 | 0.95 / 92 | 0.58 / 42 | 0.65 / 42 | 0.79 / 83 | 0.73 / 17 |
| clean_fam_hebrew_two_row | 0.55 / 35 | 0.48 / 25 | 0.63 / 58 | 0.52 / 33 | 0.58 / 25 | 0.68 / 67 | 0.59 / 0 |
| clean_swap_a | 0.81 / 84 | 0.86 / 71 | 1.00 / 100 | 0.58 / 33 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_swap_b | 0.72 / 62 | 0.62 / 38 | 0.07 / 0 | 0.89 / 96 | 1.00 / 100 | 1.00 / 100 | 0.74 / 42 |
| clean_swap | 0.82 / 83 | 0.86 / 62 | 0.67 / 50 | 0.71 / 88 | 1.00 / 100 | 1.00 / 100 | 0.99 / 100 |
| clean_two_row | 0.63 / 46 | 0.68 / 42 | 0.82 / 67 | 0.57 / 29 | 0.90 / 75 | 0.74 / 62 | 0.66 / 0 |

Two sources on REAL errors (the evidence edited to state the erroneous sentence; means over runs).

| Arm | Items | Two-sources AUC | Preference reverses | All four rows right |
|---|---|---|---|---|
| clean_cj | 15 | 0.70 | 64% | 16% |
| clean_fam_both | 15 | 0.71 | 78% | 13% |
| clean_fam_generic | 15 | 0.64 | 58% | 0% |
| clean_fam_generic_two_row | 15 | 0.58 | 40% | 0% |
| clean_fam_hebrew | 15 | 0.68 | 69% | 22% |
| clean_fam_hebrew_two_row | 15 | 0.63 | 60% | 2% |
| clean_swap_a | 15 | 0.70 | 73% | 11% |
| clean_swap_b | 15 | 0.69 | 76% | 13% |
| clean_swap | 15 | 0.70 | 64% | 24% |
| clean_two_row | 15 | 0.65 | 51% | 0% |
