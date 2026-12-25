| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| base_HEntailment | 1 run | 0.61 | 63 / 62 | 0.51 | 55% | 17% | 62 / 69 | 64 / 55 | 68 / 60 | 0.53 |
| base_HebNLI | 1 run | 0.63 | 54 / 49 | 0.53 | 51% | 23% | 65 / 60 | 43 / 36 | 53 / 47 | 0.55 |
| base_mDeBERTa-XNLI | 1 run | 0.58 | 33 / 29 | 0.53 | 52% | 25% | 38 / 35 | 27 / 23 | 38 / 34 | 0.54 |
| clean_cj | 3 seeds | 0.89-0.90 | 41 / 25 | 0.62 | 67% | 33% | 48 / 26 | 33 / 24 | 34 / 24 | 0.56 |
| clean_fam_both | 3 seeds | 0.87-0.89 | 35 / 22 | 0.61 | 63% | 33% | 39 / 22 | 30 / 23 | 32 / 22 | 0.57 |
| clean_fam_generic | 3 seeds | 0.82-0.84 | 23 / 18 | 0.56 | 58% | 26% | 22 / 12 | 23 / 24 | 19 / 15 | 0.53 |
| clean_fam_generic_two_row | 3 seeds | 0.76-0.81 | 17 / 13 | 0.57 | 62% | 28% | 19 / 9 | 16 / 17 | 16 / 15 | 0.53 |
| clean_fam_hebrew | 3 seeds | 0.84-0.85 | 37 / 24 | 0.61 | 69% | 30% | 42 / 24 | 31 / 24 | 30 / 23 | 0.56 |
| clean_fam_hebrew_two_row | 3 seeds | 0.79-0.80 | 37 / 24 | 0.61 | 69% | 35% | 44 / 22 | 29 / 26 | 29 / 19 | 0.57 |
| clean_robust_a | 3 seeds | 0.90-0.91 | 46 / 27 | 0.62 | 67% | 36% | 51 / 25 | 40 / 30 | 38 / 28 | 0.57 |
| clean_robust_b | 3 seeds | 0.89-0.91 | 45 / 28 | 0.62 | 68% | 34% | 47 / 26 | 42 / 30 | 38 / 27 | 0.57 |
| clean_robust | 3 seeds | 0.90-0.91 | 46 / 34 | 0.61 | 63% | 33% | 50 / 33 | 42 / 35 | 40 / 27 | 0.57 |
| clean_swap | 3 seeds | 0.89-0.90 | 47 / 34 | 0.61 | 60% | 34% | 53 / 34 | 41 / 33 | 41 / 30 | 0.57 |
| clean_two_row | 3 seeds | 0.83-0.84 | 45 / 31 | 0.61 | 70% | 35% | 49 / 29 | 41 / 33 | 39 / 27 | 0.58 |
| clean_without_gender | 3 seeds | 0.88-0.89 | 37 / 21 | 0.60 | 67% | 34% | 42 / 21 | 32 / 22 | 32 / 23 | 0.55 |
| clean_without_root | 3 seeds | 0.89-0.90 | 34 / 24 | 0.61 | 68% | 27% | 37 / 23 | 32 / 24 | 32 / 23 | 0.55 |
| clean_without_tense | 3 seeds | 0.88-0.90 | 39 / 25 | 0.61 | 69% | 34% | 41 / 22 | 36 / 27 | 34 / 24 | 0.57 |
| four_row | 3 seeds | 0.88-0.91 | 53 / 36 | 0.61 | 64% | 36% | 56 / 33 | 49 / 39 | 39 / 28 | 0.58 |
| nli_start | 3 seeds | 0.91-0.92 | 47 / 28 | 0.63 | 68% | 36% | 57 / 25 | 36 / 30 | 35 / 25 | 0.59 |
| nli_start_two_row | 3 seeds | 0.85-0.85 | 53 / 31 | 0.64 | 72% | 37% | 65 / 31 | 39 / 31 | 39 / 29 | 0.60 |
| qwen_zero | 1 run | 0.75 | 49 / 34 | 0.61 | 74% | 33% | 58 / 31 | 39 / 36 | 43 / 31 | 0.60 |
| two_row | 3 seeds | 0.82-0.84 | 53 / 35 | 0.63 | 70% | 36% | 59 / 32 | 47 / 38 | 40 / 28 | 0.59 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj | 0.95 | 0.83 | 0.59 | 40 / 25 | 0.62 | 63% |
| clean_fam_both | 0.94 | 0.82 | 0.59 | 36 / 22 | 0.61 | 64% |
| clean_fam_generic | 0.95 | 0.65 | 0.57 | 22 / 18 | 0.56 | 62% |
| clean_fam_generic_two_row | 0.91 | 0.62 | 0.57 | 16 / 13 | 0.56 | 63% |
| clean_fam_hebrew | 0.85 | 0.86 | 0.58 | 39 / 24 | 0.61 | 72% |
| clean_fam_hebrew_two_row | 0.81 | 0.80 | 0.59 | 37 / 24 | 0.61 | 69% |
| clean_robust_a | 0.95 | 0.85 | 0.60 | 46 / 27 | 0.63 | 71% |
| clean_robust_b | 0.95 | 0.84 | 0.60 | 45 / 28 | 0.63 | 67% |
| clean_robust | 0.95 | 0.84 | 0.59 | 51 / 34 | 0.62 | 64% |
| clean_swap | 0.94 | 0.82 | 0.60 | 48 / 34 | 0.61 | 63% |
| clean_two_row | 0.90 | 0.76 | 0.61 | 46 / 31 | 0.61 | 68% |
| clean_without_gender | 0.94 | 0.82 | 0.60 | 35 / 21 | 0.60 | 67% |
| clean_without_root | 0.95 | 0.82 | 0.59 | 38 / 24 | 0.61 | 71% |
| clean_without_tense | 0.94 | 0.82 | 0.60 | 39 / 25 | 0.62 | 71% |
| four_row | 0.94 | 0.87 | 0.57 | 53 / 36 | 0.62 | 66% |
| nli_start | 0.96 | 0.86 | 0.53 | 47 / 28 | 0.64 | 70% |
| nli_start_two_row | 0.91 | 0.78 | 0.55 | 52 / 31 | 0.64 | 70% |
| qwen_zero | 0.83 | 0.65 | 0.50 | 50 / 34 | 0.62 | 74% |
| two_row | 0.90 | 0.76 | 0.56 | 52 / 35 | 0.62 | 66% |

Controls (means over the runs of an arm; for fold arms the real pairs include the training folds, so read them on the seed arms). Name, number and negation edits cannot break agreement in the edited evidence. Same evidence: the erroneous and the corrected sentence are both scored against the evidence of the corrected one.

Seed arms pool their seeds (rates are means over seeds). Fold arms use, for each item, the model that did not train on its article.
Err flagged when 20% of corr are: the threshold is moved so that every row flags 20% of the corrected sentences, which makes models with different score scales comparable (the 0.5 threshold does not, especially for the untrained baselines).
Pairs: 92 sentence pairs of 88 real errors, flagged = P(supported) < 0.5. Sentences: recorded-error sentences against the other sentences of the same real summaries (before screening).
The split into families is the authors' own reading and has no human check.

One wrong word in a faithful sentence: share (%) of the edited / the faithful sentences flagged, by kind of edit (means over runs).

| Arm | All | AUC | Edited below faithful | construct | definiteness | entity | gender | letter_swap | number_digit | prefix | pronoun_suffix | root_pattern | tense |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base_HEntailment | 57 / 51 | 0.54 | 67% | 60 / 60 | 44 / 48 | 83 / 65 | 57 / 52 | 46 / 46 | 75 / 46 | 60 / 60 | 61 / 61 | 48 / 44 | 44 / 39 |
| base_HebNLI | 51 / 43 | 0.57 | 62% | 60 / 60 | 36 / 40 | 61 / 43 | 61 / 57 | 46 / 33 | 79 / 33 | 40 / 53 | 56 / 56 | 40 / 40 | 33 / 33 |
| base_mDeBERTa-XNLI | 40 / 30 | 0.55 | 56% | 40 / 20 | 36 / 28 | 35 / 30 | 39 / 39 | 29 / 21 | 67 / 21 | 47 / 47 | 50 / 50 | 36 / 36 | 17 / 6 |
| clean_cj | 65 / 14 | 0.82 | 89% | 33 / 27 | 37 / 23 | 77 / 10 | 71 / 10 | 78 / 13 | 88 / 11 | 29 / 16 | 76 / 17 | 57 / 8 | 70 / 17 |
| clean_fam_both | 62 / 12 | 0.82 | 89% | 33 / 27 | 35 / 20 | 78 / 7 | 71 / 6 | 71 / 6 | 86 / 12 | 22 / 18 | 70 / 15 | 49 / 8 | 76 / 19 |
| clean_fam_generic | 30 / 8 | 0.66 | 79% | 0 / 0 | 13 / 13 | 67 / 10 | 13 / 9 | 29 / 4 | 85 / 8 | 18 / 18 | 13 / 6 | 19 / 4 | 2 / 2 |
| clean_fam_generic_two_row | 29 / 7 | 0.67 | 79% | 7 / 7 | 12 / 12 | 64 / 7 | 14 / 4 | 28 / 4 | 82 / 8 | 16 / 16 | 13 / 6 | 19 / 1 | 2 / 4 |
| clean_fam_hebrew | 66 / 12 | 0.85 | 90% | 33 / 20 | 49 / 19 | 64 / 4 | 84 / 7 | 79 / 15 | 69 / 8 | 27 / 13 | 76 / 13 | 63 / 8 | 81 / 19 |
| clean_fam_hebrew_two_row | 64 / 10 | 0.85 | 92% | 33 / 7 | 53 / 16 | 59 / 12 | 75 / 4 | 81 / 15 | 57 / 7 | 13 / 9 | 72 / 9 | 65 / 3 | 93 / 22 |
| clean_robust_a | 69 / 21 | 0.82 | 89% | 47 / 40 | 45 / 32 | 78 / 17 | 68 / 13 | 85 / 21 | 88 / 14 | 40 / 31 | 74 / 20 | 64 / 15 | 80 / 26 |
| clean_robust_b | 71 / 18 | 0.83 | 87% | 47 / 40 | 52 / 31 | 83 / 12 | 72 / 9 | 85 / 21 | 88 / 12 | 42 / 22 | 76 / 20 | 59 / 8 | 80 / 24 |
| clean_robust | 70 / 17 | 0.83 | 87% | 47 / 47 | 45 / 29 | 81 / 10 | 78 / 9 | 90 / 14 | 88 / 12 | 40 / 27 | 72 / 20 | 59 / 11 | 80 / 19 |
| clean_swap | 73 / 22 | 0.82 | 89% | 40 / 33 | 53 / 39 | 81 / 19 | 80 / 13 | 85 / 24 | 88 / 14 | 42 / 29 | 81 / 30 | 65 / 9 | 85 / 20 |
| clean_two_row | 71 / 16 | 0.85 | 92% | 53 / 27 | 35 / 19 | 75 / 19 | 81 / 9 | 82 / 11 | 86 / 12 | 31 / 18 | 81 / 20 | 67 / 8 | 98 / 26 |
| clean_without_gender | 64 / 17 | 0.80 | 84% | 33 / 33 | 43 / 29 | 81 / 10 | 57 / 16 | 79 / 14 | 86 / 11 | 38 / 20 | 59 / 22 | 56 / 7 | 78 / 20 |
| clean_without_root | 64 / 16 | 0.81 | 88% | 40 / 27 | 49 / 36 | 77 / 12 | 75 / 12 | 51 / 6 | 86 / 12 | 38 / 24 | 78 / 13 | 51 / 12 | 76 / 20 |
| clean_without_tense | 61 / 15 | 0.77 | 87% | 27 / 33 | 47 / 29 | 77 / 7 | 68 / 13 | 75 / 7 | 86 / 11 | 38 / 20 | 76 / 22 | 55 / 11 | 19 / 17 |
| four_row | 68 / 20 | 0.83 | 89% | 60 / 47 | 40 / 29 | 83 / 14 | 75 / 19 | 81 / 22 | 88 / 11 | 24 / 24 | 78 / 24 | 64 / 16 | 70 / 17 |
| nli_start | 68 / 19 | 0.83 | 87% | 20 / 7 | 45 / 31 | 72 / 17 | 83 / 25 | 86 / 21 | 83 / 3 | 36 / 31 | 72 / 15 | 60 / 17 | 78 / 13 |
| nli_start_two_row | 74 / 19 | 0.86 | 90% | 27 / 20 | 45 / 23 | 75 / 22 | 88 / 19 | 93 / 19 | 86 / 11 | 49 / 31 | 76 / 17 | 71 / 15 | 85 / 20 |
| qwen_zero | 47 / 29 | 0.65 | 72% | 20 / 20 | 24 / 28 | 70 / 30 | 57 / 43 | 54 / 38 | 88 / 21 | 33 / 33 | 33 / 33 | 48 / 24 | 6 / 11 |
| two_row | 71 / 16 | 0.85 | 92% | 53 / 40 | 36 / 24 | 78 / 13 | 83 / 19 | 83 / 15 | 82 / 10 | 36 / 16 | 80 / 17 | 67 / 9 | 96 / 22 |

Role swap (48 hand-written items: both passages hold the same words, only who-did-what differs). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | agent_patient | direction_prefix | gender_pronoun | negation | number | tense |
|---|---|---|---|---|---|---|---|
| base_HEntailment | 0.51 / 35 | 0.63 / 50 | 0.89 / 88 | 0.47 / 12 | 0.21 / 0 | 0.41 / 12 | 0.59 / 50 |
| base_HebNLI | 0.99 / 100 | 1.00 / 100 | 1.00 / 100 | 0.98 / 100 | 1.00 / 100 | 1.00 / 100 | 0.93 / 100 |
| base_mDeBERTa-XNLI | 0.89 / 92 | 0.89 / 88 | 1.00 / 100 | 0.62 / 62 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_cj | 0.69 / 50 | 0.50 / 8 | 0.93 / 92 | 0.54 / 12 | 0.92 / 88 | 0.97 / 100 | 0.70 / 0 |
| clean_fam_both | 0.70 / 60 | 0.84 / 75 | 0.92 / 83 | 0.56 / 29 | 0.86 / 75 | 0.91 / 79 | 0.74 / 17 |
| clean_fam_generic | 0.72 / 63 | 0.81 / 50 | 0.92 / 88 | 0.56 / 38 | 0.96 / 92 | 0.96 / 92 | 0.59 / 21 |
| clean_fam_generic_two_row | 0.65 / 63 | 0.69 / 46 | 0.79 / 83 | 0.58 / 29 | 0.92 / 96 | 0.89 / 75 | 0.59 / 50 |
| clean_fam_hebrew | 0.63 / 44 | 0.49 / 12 | 0.96 / 88 | 0.58 / 42 | 0.57 / 25 | 0.88 / 92 | 0.74 / 8 |
| clean_fam_hebrew_two_row | 0.56 / 33 | 0.53 / 25 | 0.56 / 38 | 0.58 / 21 | 0.62 / 42 | 0.80 / 75 | 0.60 / 0 |
| clean_robust_a | 0.88 / 90 | 0.94 / 75 | 0.83 / 75 | 0.82 / 88 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_robust_b | 0.93 / 96 | 0.91 / 79 | 0.98 / 96 | 0.93 / 100 | 1.00 / 100 | 1.00 / 100 | 0.99 / 100 |
| clean_robust | 0.94 / 98 | 0.96 / 88 | 1.00 / 100 | 0.92 / 100 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_swap | 0.88 / 90 | 0.90 / 83 | 0.95 / 92 | 0.76 / 67 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_two_row | 0.62 / 42 | 0.65 / 42 | 0.84 / 79 | 0.54 / 4 | 0.74 / 46 | 0.74 / 79 | 0.65 / 4 |
| clean_without_gender | 0.67 / 47 | 0.58 / 21 | 0.91 / 92 | 0.55 / 33 | 0.86 / 62 | 0.84 / 71 | 0.68 / 0 |
| clean_without_root | 0.64 / 49 | 0.72 / 54 | 0.85 / 83 | 0.58 / 25 | 0.70 / 38 | 0.80 / 79 | 0.75 / 17 |
| clean_without_tense | 0.67 / 47 | 0.65 / 46 | 0.91 / 83 | 0.56 / 17 | 0.80 / 58 | 0.79 / 67 | 0.66 / 12 |
| four_row | 0.69 / 57 | 0.62 / 33 | 0.94 / 88 | 0.54 / 8 | 1.00 / 100 | 0.93 / 92 | 0.62 / 21 |
| nli_start | 0.99 / 97 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 | 0.95 / 83 |
| nli_start_two_row | 0.98 / 85 | 1.00 / 100 | 1.00 / 100 | 0.99 / 88 | 1.00 / 100 | 1.00 / 100 | 0.77 / 21 |
| qwen_zero | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 | 0.99 / 100 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| two_row | 0.60 / 55 | 0.69 / 50 | 0.94 / 96 | 0.51 / 4 | 0.98 / 100 | 0.84 / 79 | 0.50 / 0 |

Two sources on REAL errors (the evidence edited to state the erroneous sentence; means over runs).

| Arm | Items | Two-sources AUC | Preference reverses | All four rows right |
|---|---|---|---|---|
| base_HEntailment | 15 | 0.55 | 47% | 7% |
| base_HebNLI | 15 | 0.56 | 33% | 0% |
| base_mDeBERTa-XNLI | 15 | 0.54 | 33% | 0% |
| clean_cj | 15 | 0.70 | 76% | 16% |
| clean_fam_both | 15 | 0.68 | 67% | 18% |
| clean_fam_generic | 15 | 0.61 | 47% | 0% |
| clean_fam_generic_two_row | 15 | 0.59 | 47% | 0% |
| clean_fam_hebrew | 15 | 0.67 | 78% | 22% |
| clean_fam_hebrew_two_row | 15 | 0.64 | 51% | 0% |
| clean_robust_a | 15 | 0.70 | 69% | 13% |
| clean_robust_b | 15 | 0.73 | 69% | 24% |
| clean_robust | 15 | 0.69 | 78% | 18% |
| clean_swap | 15 | 0.70 | 67% | 18% |
| clean_two_row | 15 | 0.64 | 44% | 2% |
| clean_without_gender | 15 | 0.71 | 76% | 11% |
| clean_without_root | 15 | 0.67 | 73% | 11% |
| clean_without_tense | 15 | 0.71 | 71% | 16% |
| four_row | 15 | 0.68 | 73% | 13% |
| nli_start | 15 | 0.69 | 67% | 20% |
| nli_start_two_row | 15 | 0.65 | 51% | 7% |
| qwen_zero | 15 | 0.69 | 60% | 0% |
| two_row | 15 | 0.66 | 53% | 2% |

Misleading overlap (48 hand-written items: the evidence says the fact in other words, and a distractor holds the word of the unsupported sentence, so word matching favours the wrong one). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | gender | negation | number | tense |
|---|---|---|---|---|---|
| clean_cj | 0.67 / 45 | 0.89 / 78 | 0.45 / 3 | 0.95 / 94 | 0.44 / 6 |
| clean_fam_both | 0.64 / 48 | 0.93 / 78 | 0.33 / 0 | 0.89 / 94 | 0.52 / 19 |
| clean_fam_generic | 0.60 / 56 | 0.63 / 64 | 0.35 / 0 | 0.86 / 86 | 0.62 / 72 |
| clean_fam_generic_two_row | 0.64 / 56 | 0.79 / 81 | 0.41 / 14 | 0.85 / 83 | 0.58 / 47 |
| clean_fam_hebrew | 0.60 / 47 | 0.80 / 69 | 0.55 / 25 | 0.73 / 69 | 0.45 / 22 |
| clean_fam_hebrew_two_row | 0.59 / 34 | 0.94 / 94 | 0.54 / 19 | 0.48 / 22 | 0.42 / 0 |
| clean_robust_a | 0.84 / 62 | 0.99 / 100 | 0.51 / 8 | 1.00 / 100 | 0.71 / 42 |
| clean_robust_b | 0.98 / 98 | 0.97 / 94 | 0.98 / 97 | 1.00 / 100 | 1.00 / 100 |
| clean_robust | 0.99 / 97 | 1.00 / 100 | 0.99 / 97 | 1.00 / 100 | 0.93 / 89 |
| clean_swap | 0.83 / 65 | 0.97 / 92 | 0.50 / 8 | 1.00 / 100 | 0.80 / 58 |
| clean_two_row | 0.57 / 33 | 0.97 / 97 | 0.35 / 0 | 0.52 / 31 | 0.44 / 3 |
| clean_without_gender | 0.61 / 42 | 0.81 / 75 | 0.33 / 0 | 0.86 / 89 | 0.47 / 6 |
| clean_without_root | 0.59 / 44 | 0.91 / 86 | 0.29 / 0 | 0.77 / 89 | 0.40 / 0 |
| clean_without_tense | 0.60 / 60 | 0.90 / 92 | 0.26 / 6 | 0.87 / 94 | 0.58 / 50 |
| four_row | 0.50 / 33 | 0.83 / 72 | 0.24 / 0 | 0.58 / 56 | 0.41 / 3 |
| nli_start | 0.91 / 90 | 0.98 / 100 | 0.91 / 92 | 0.96 / 100 | 0.85 / 67 |
| nli_start_two_row | 0.81 / 73 | 0.96 / 97 | 0.84 / 69 | 0.78 / 97 | 0.68 / 28 |
| qwen_zero | 0.67 / 44 | 0.82 / 75 | 0.68 / 25 | 0.67 / 67 | 0.38 / 8 |
| two_row | 0.52 / 24 | 0.98 / 97 | 0.15 / 0 | 0.39 / 0 | 0.48 / 0 |

Second real-pair test (87 pairs from all 15 LLMs, 42 from the newer ones; corrections accepted by two blinded LLM judges). Means over runs.

| Arm | AUC | Erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC newer LLMs | AUC older LLMs |
|---|---|---|---|---|---|---|
| clean_cj | 0.598 | 34% / 20% | 62% | 24% | 0.64 | 0.56 |
| clean_fam_both | 0.582 | 33% / 23% | 57% | 19% | 0.62 | 0.55 |
| clean_fam_generic | 0.534 | 15% / 15% | 62% | 7% | 0.52 | 0.56 |
| clean_fam_generic_two_row | 0.546 | 15% / 12% | 64% | 7% | 0.55 | 0.55 |
| clean_fam_hebrew | 0.596 | 29% / 18% | 63% | 18% | 0.66 | 0.54 |
| clean_fam_hebrew_two_row | 0.595 | 26% / 16% | 61% | 18% | 0.67 | 0.53 |
| clean_robust_a | 0.598 | 37% / 24% | 62% | 23% | 0.64 | 0.56 |
| clean_robust_b | 0.599 | 36% / 22% | 64% | 24% | 0.64 | 0.57 |
| clean_robust | 0.593 | 39% / 25% | 63% | 21% | 0.64 | 0.55 |
| clean_swap | 0.593 | 38% / 26% | 66% | 23% | 0.62 | 0.57 |
| clean_two_row | 0.611 | 35% / 21% | 65% | 21% | 0.66 | 0.57 |
| clean_without_gender | 0.579 | 33% / 21% | 62% | 18% | 0.61 | 0.55 |
| clean_without_root | 0.570 | 32% / 20% | 56% | 20% | 0.61 | 0.53 |
| clean_without_tense | 0.589 | 35% / 23% | 62% | 22% | 0.63 | 0.55 |
| four_row | 0.615 | 39% / 22% | 70% | 25% | 0.65 | 0.59 |
| nli_start | 0.616 | 36% / 24% | 62% | 26% | 0.64 | 0.59 |
| nli_start_two_row | 0.633 | 39% / 23% | 67% | 26% | 0.68 | 0.59 |
| qwen_zero | 0.565 | 43% / 34% | 57% | 25% | 0.53 | 0.59 |
| two_row | 0.630 | 39% / 24% | 66% | 24% | 0.68 | 0.59 |

Selected real pairs (81 errors, 28 from the newer LLMs, chosen by reading without model scores: clear factual error of an injected family, no typos or weak differences, at most two per article). Scores are means over the seeds of an arm; the interval is a bootstrap over pairs.

| Arm | Runs | AUC, all 175 errors | AUC, selected | Selected: erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC selected, newer LLMs | AUC selected, older LLMs | AUC, not selected |
|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 | 0.611 | 0.639 [0.57, 0.71] | 37% / 17% | 59% | 28% | 0.64 | 0.64 | 0.59 |
| clean_fam_both | 3 | 0.605 | 0.627 [0.56, 0.69] | 37% / 23% | 55% | 29% | 0.64 | 0.63 | 0.59 |
| clean_fam_generic | 3 | 0.547 | 0.564 [0.51, 0.61] | 21% / 13% | 59% | 13% | 0.53 | 0.59 | 0.53 |
| clean_fam_generic_two_row | 3 | 0.568 | 0.581 [0.53, 0.63] | 17% / 13% | 63% | 16% | 0.55 | 0.60 | 0.56 |
| clean_fam_hebrew | 3 | 0.609 | 0.635 [0.58, 0.70] | 29% / 17% | 67% | 27% | 0.70 | 0.60 | 0.58 |
| clean_fam_hebrew_two_row | 3 | 0.611 | 0.631 [0.57, 0.70] | 27% / 16% | 67% | 26% | 0.72 | 0.59 | 0.60 |
| clean_robust_a | 3 | 0.613 | 0.640 [0.58, 0.71] | 44% / 22% | 66% | 35% | 0.65 | 0.64 | 0.59 |
| clean_robust_b | 3 | 0.612 | 0.649 [0.59, 0.71] | 41% / 26% | 66% | 37% | 0.64 | 0.65 | 0.58 |
| clean_robust | 3 | 0.608 | 0.635 [0.57, 0.70] | 46% / 28% | 60% | 32% | 0.65 | 0.63 | 0.59 |
| clean_swap | 3 | 0.609 | 0.639 [0.57, 0.70] | 46% / 27% | 63% | 33% | 0.67 | 0.63 | 0.58 |
| clean_two_row | 3 | 0.617 | 0.640 [0.58, 0.71] | 37% / 23% | 63% | 29% | 0.68 | 0.62 | 0.60 |
| clean_without_gender | 3 | 0.599 | 0.626 [0.57, 0.69] | 39% / 22% | 65% | 33% | 0.63 | 0.62 | 0.57 |
| clean_without_root | 3 | 0.597 | 0.630 [0.56, 0.69] | 35% / 21% | 60% | 33% | 0.63 | 0.63 | 0.57 |
| clean_without_tense | 3 | 0.603 | 0.626 [0.56, 0.69] | 39% / 23% | 65% | 32% | 0.65 | 0.61 | 0.58 |
| four_row | 3 | 0.618 | 0.640 [0.58, 0.71] | 50% / 30% | 61% | 30% | 0.64 | 0.63 | 0.60 |
| nli_start | 3 | 0.629 | 0.688 [0.62, 0.75] | 44% / 20% | 68% | 40% | 0.66 | 0.70 | 0.58 |
| nli_start_two_row | 3 | 0.641 | 0.690 [0.62, 0.75] | 46% / 21% | 68% | 43% | 0.72 | 0.68 | 0.60 |
| qwen_zero | 1 | 0.590 | 0.594 [0.54, 0.65] | 41% / 30% | 66% | 26% | 0.53 | 0.62 | 0.59 |
| two_row | 3 | 0.634 | 0.638 [0.57, 0.70] | 49% / 33% | 62% | 32% | 0.68 | 0.61 | 0.64 |
