| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| base_HEntailment | 1 run | 0.61 | 63 / 62 | 0.51 | 55% | 17% | 62 / 69 | 64 / 55 | 68 / 60 | 0.53 |
| base_HebNLI | 1 run | 0.63 | 54 / 49 | 0.53 | 51% | 23% | 65 / 60 | 43 / 36 | 53 / 47 | 0.55 |
| base_mDeBERTa-XNLI | 1 run | 0.58 | 33 / 29 | 0.53 | 52% | 25% | 38 / 35 | 27 / 23 | 38 / 34 | 0.54 |
| clean_cj_real_pairs | 5 folds | 0.90-0.91 | 40 / 30 | 0.61 | 64% | 32% | 46 / 27 | 34 / 34 | -- | -- |
| clean_cj | 3 seeds | 0.89-0.91 | 46 / 30 | 0.63 | 63% | 37% | 51 / 28 | 41 / 32 | 40 / 28 | 0.57 |
| evidence_only | 1 seed | 0.63 | 28 / 16 | 0.57 | 57% | 32% | 27 / 15 | 30 / 18 | 28 / 21 | 0.53 |
| fam_both | 3 seeds | 0.88-0.89 | 41 / 29 | 0.61 | 66% | 33% | 47 / 28 | 35 / 30 | 32 / 23 | 0.57 |
| fam_generic | 3 seeds | 0.79-0.81 | 24 / 18 | 0.55 | 60% | 25% | 22 / 14 | 26 / 23 | 16 / 14 | 0.54 |
| fam_hebrew | 3 seeds | 0.86-0.88 | 46 / 32 | 0.61 | 62% | 34% | 49 / 30 | 42 / 35 | 34 / 24 | 0.56 |
| four_row_fluent | 3 seeds | 0.89-0.90 | 46 / 32 | 0.60 | 64% | 32% | 51 / 30 | 41 / 35 | 36 / 25 | 0.58 |
| four_row_keep | 1 seed | 0.90 | 46 / 29 | 0.61 | 63% | 29% | 46 / 25 | 45 / 34 | 36 / 24 | 0.57 |
| four_row_long | 1 seed | 0.93 | 48 / 30 | 0.64 | 70% | 36% | 52 / 27 | 43 / 34 | 36 / 26 | 0.58 |
| four_row | 3 seeds | 0.89-0.92 | 50 / 34 | 0.61 | 66% | 32% | 55 / 31 | 45 / 37 | 37 / 27 | 0.58 |
| nli_fam_both | 3 seeds | 0.88-0.89 | 46 / 28 | 0.63 | 65% | 34% | 53 / 20 | 39 / 36 | 35 / 24 | 0.60 |
| nli_fam_generic | 3 seeds | 0.79-0.80 | 25 / 18 | 0.58 | 67% | 28% | 26 / 14 | 23 / 23 | 17 / 13 | 0.55 |
| nli_fam_hebrew | 3 seeds | 0.86-0.87 | 48 / 31 | 0.61 | 63% | 38% | 58 / 30 | 37 / 33 | 36 / 26 | 0.59 |
| nli_start | 3 seeds | 0.91-0.91 | 44 / 29 | 0.64 | 69% | 35% | 53 / 26 | 35 / 32 | 34 / 25 | 0.59 |
| nli_start_two_row | 3 seeds | 0.84-0.86 | 46 / 26 | 0.64 | 71% | 37% | 60 / 27 | 32 / 25 | 35 / 26 | 0.60 |
| no_margin | 3 seeds | 0.88-0.90 | 49 / 33 | 0.59 | 63% | 33% | 52 / 28 | 46 / 39 | 38 / 26 | 0.57 |
| no_unrelated | 3 seeds | 0.88-0.91 | 52 / 32 | 0.61 | 65% | 34% | 56 / 28 | 47 / 36 | 38 / 23 | 0.59 |
| qwen_zero | 1 run | 0.74 | 48 / 32 | 0.62 | 77% | 33% | 58 / 29 | 36 / 34 | 42 / 31 | 0.60 |
| real_both | 5 folds | 0.88-0.90 | 42 / 25 | 0.62 | 64% | 35% | 46 / 23 | 39 / 27 | 36 / 17 | 0.65 |
| real_pairs | 5 folds | 0.90-0.92 | 43 / 27 | 0.61 | 59% | 30% | 48 / 25 | 39 / 30 | -- | -- |
| real_pairs_s13 | 5 folds | 0.90-0.92 | 51 / 35 | 0.61 | 59% | 33% | 54 / 29 | 48 / 41 | -- | -- |
| real_pairs_s7 | 5 folds | 0.90-0.91 | 39 / 27 | 0.60 | 60% | 30% | 44 / 25 | 34 / 30 | -- | -- |
| real_sent | 5 folds | 0.89-0.91 | 41 / 28 | 0.59 | 58% | 35% | 50 / 29 | 32 / 27 | 33 / 18 | 0.62 |
| two_row_ce | 3 seeds | 0.82-0.85 | 56 / 35 | 0.62 | 62% | 35% | 60 / 31 | 51 / 39 | 42 / 27 | 0.59 |
| two_row_matched | 3 seeds | 0.83-0.83 | 43 / 30 | 0.61 | 74% | 32% | 49 / 26 | 37 / 34 | 34 / 23 | 0.58 |
| two_row | 3 seeds | 0.83-0.84 | 52 / 34 | 0.61 | 72% | 32% | 56 / 29 | 48 / 40 | 39 / 26 | 0.59 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj_real_pairs | 0.96 | 0.85 | 0.59 | 65 / 21 | 0.80 | 90% |
| clean_cj | 0.95 | 0.84 | 0.60 | 46 / 30 | 0.63 | 65% |
| evidence_only | 0.66 | 0.59 | 0.74 | 27 / 16 | 0.58 | 59% |
| fam_both | 0.94 | 0.85 | 0.57 | 42 / 29 | 0.61 | 66% |
| fam_generic | 0.93 | 0.64 | 0.54 | 21 / 18 | 0.56 | 64% |
| fam_hebrew | 0.87 | 0.89 | 0.56 | 48 / 32 | 0.62 | 66% |
| four_row_fluent | 0.95 | 0.84 | 0.56 | 47 / 32 | 0.61 | 67% |
| four_row_keep | 0.95 | 0.84 | 0.56 | 45 / 29 | 0.62 | 68% |
| four_row_long | 0.95 | 0.93 | 0.57 | 47 / 30 | 0.63 | 66% |
| four_row | 0.95 | 0.86 | 0.57 | 50 / 34 | 0.62 | 66% |
| nli_fam_both | 0.94 | 0.82 | 0.54 | 46 / 28 | 0.62 | 67% |
| nli_fam_generic | 0.94 | 0.61 | 0.52 | 24 / 18 | 0.58 | 66% |
| nli_fam_hebrew | 0.88 | 0.87 | 0.54 | 49 / 31 | 0.62 | 67% |
| nli_start | 0.96 | 0.85 | 0.54 | 47 / 29 | 0.64 | 71% |
| nli_start_two_row | 0.91 | 0.77 | 0.55 | 45 / 26 | 0.64 | 69% |
| no_margin | 0.95 | 0.85 | 0.55 | 50 / 33 | 0.61 | 65% |
| no_unrelated | 0.94 | 0.86 | 0.58 | 51 / 32 | 0.62 | 68% |
| qwen_zero | 0.83 | 0.65 | 0.50 | 48 / 32 | 0.63 | 76% |
| real_both | 0.94 | 0.83 | 0.57 | 71 / 34 | 0.75 | 86% |
| real_pairs | 0.96 | 0.87 | 0.56 | 66 / 20 | 0.81 | 89% |
| real_pairs_s13 | 0.96 | 0.86 | 0.57 | 68 / 24 | 0.78 | 87% |
| real_pairs_s7 | 0.96 | 0.86 | 0.56 | 68 / 24 | 0.80 | 89% |
| real_sent | 0.95 | 0.84 | 0.58 | 61 / 41 | 0.63 | 68% |
| two_row_ce | 0.91 | 0.76 | 0.56 | 54 / 35 | 0.62 | 62% |
| two_row_matched | 0.90 | 0.76 | 0.58 | 42 / 30 | 0.61 | 70% |
| two_row | 0.90 | 0.76 | 0.57 | 51 / 34 | 0.61 | 71% |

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
| clean_cj_real_pairs | 68 / 15 | 0.83 | 90% | 48 / 28 | 43 / 30 | 80 / 10 | 77 / 9 | 76 / 14 | 87 / 12 | 40 / 24 | 72 / 16 | 53 / 6 | 86 / 17 |
| clean_cj | 71 / 19 | 0.83 | 89% | 40 / 27 | 40 / 27 | 83 / 16 | 84 / 7 | 82 / 21 | 88 / 15 | 42 / 24 | 78 / 24 | 61 / 11 | 83 / 26 |
| evidence_only | 34 / 12 | 0.69 | 86% | 20 / 20 | 0 / 0 | 52 / 13 | 61 / 26 | 71 / 21 | 25 / 4 | 13 / 13 | 22 / 17 | 32 / 4 | 22 / 17 |
| fam_both | 60 / 15 | 0.79 | 86% | 60 / 40 | 36 / 27 | 75 / 12 | 70 / 17 | 64 / 14 | 83 / 8 | 22 / 22 | 50 / 13 | 63 / 5 | 63 / 15 |
| fam_generic | 28 / 8 | 0.66 | 74% | 20 / 20 | 9 / 9 | 68 / 10 | 19 / 12 | 18 / 1 | 83 / 7 | 9 / 9 | 9 / 7 | 20 / 4 | 6 / 6 |
| fam_hebrew | 64 / 14 | 0.82 | 90% | 40 / 20 | 45 / 23 | 64 / 9 | 81 / 13 | 81 / 21 | 56 / 3 | 22 / 18 | 80 / 11 | 65 / 11 | 76 / 19 |
| four_row_fluent | 66 / 19 | 0.82 | 90% | 60 / 53 | 40 / 27 | 78 / 12 | 77 / 22 | 82 / 18 | 88 / 11 | 20 / 22 | 70 / 20 | 57 / 11 | 76 / 22 |
| four_row_keep | 65 / 18 | 0.81 | 88% | 80 / 60 | 40 / 28 | 78 / 13 | 70 / 13 | 83 / 29 | 88 / 12 | 20 / 20 | 72 / 22 | 48 / 4 | 72 / 11 |
| four_row_long | 69 / 18 | 0.84 | 92% | 40 / 40 | 48 / 32 | 83 / 17 | 83 / 13 | 75 / 25 | 83 / 12 | 40 / 20 | 83 / 11 | 56 / 8 | 72 / 17 |
| four_row | 67 / 18 | 0.83 | 90% | 60 / 47 | 40 / 31 | 80 / 14 | 77 / 13 | 78 / 15 | 86 / 11 | 24 / 24 | 80 / 20 | 64 / 15 | 69 / 17 |
| nli_fam_both | 66 / 18 | 0.82 | 86% | 20 / 20 | 43 / 31 | 67 / 20 | 83 / 25 | 72 / 17 | 82 / 1 | 60 / 33 | 72 / 17 | 55 / 5 | 70 / 13 |
| nli_fam_generic | 26 / 8 | 0.65 | 73% | 13 / 20 | 11 / 8 | 62 / 12 | 23 / 20 | 15 / 7 | 79 / 0 | 18 / 13 | 6 / 6 | 8 / 4 | 4 / 6 |
| nli_fam_hebrew | 76 / 24 | 0.84 | 87% | 33 / 33 | 61 / 31 | 72 / 23 | 94 / 28 | 88 / 36 | 82 / 8 | 47 / 38 | 80 / 9 | 69 / 20 | 91 / 22 |
| nli_start | 68 / 19 | 0.84 | 88% | 27 / 27 | 41 / 29 | 70 / 19 | 88 / 20 | 86 / 25 | 83 / 3 | 36 / 29 | 70 / 13 | 63 / 16 | 81 / 17 |
| nli_start_two_row | 68 / 16 | 0.86 | 90% | 20 / 20 | 37 / 13 | 71 / 17 | 83 / 17 | 83 / 18 | 85 / 8 | 38 / 24 | 76 / 11 | 61 / 12 | 85 / 20 |
| no_margin | 65 / 18 | 0.81 | 87% | 53 / 47 | 29 / 27 | 77 / 13 | 74 / 16 | 79 / 19 | 85 / 7 | 33 / 20 | 72 / 24 | 56 / 11 | 76 / 19 |
| no_unrelated | 67 / 17 | 0.82 | 89% | 47 / 40 | 39 / 29 | 78 / 14 | 71 / 12 | 83 / 21 | 86 / 8 | 24 / 20 | 74 / 19 | 61 / 8 | 78 / 19 |
| qwen_zero | 47 / 28 | 0.65 | 72% | 20 / 20 | 24 / 28 | 70 / 26 | 57 / 43 | 54 / 33 | 88 / 21 | 33 / 33 | 33 / 33 | 48 / 28 | 6 / 11 |
| real_both | 64 / 17 | 0.81 | 88% | 56 / 44 | 34 / 28 | 80 / 11 | 76 / 21 | 74 / 15 | 84 / 7 | 31 / 20 | 58 / 22 | 60 / 12 | 71 / 14 |
| real_pairs | 65 / 16 | 0.82 | 89% | 56 / 28 | 46 / 33 | 81 / 11 | 70 / 17 | 77 / 16 | 84 / 7 | 32 / 21 | 60 / 16 | 54 / 13 | 71 / 9 |
| real_pairs_s13 | 67 / 17 | 0.83 | 92% | 56 / 44 | 36 / 30 | 81 / 12 | 77 / 14 | 77 / 15 | 88 / 9 | 28 / 25 | 73 / 16 | 66 / 10 | 72 / 17 |
| real_pairs_s7 | 66 / 16 | 0.83 | 91% | 48 / 44 | 47 / 26 | 80 / 13 | 78 / 17 | 77 / 12 | 84 / 10 | 25 / 24 | 64 / 13 | 60 / 7 | 72 / 12 |
| real_sent | 66 / 18 | 0.82 | 88% | 52 / 40 | 34 / 29 | 80 / 12 | 75 / 19 | 75 / 19 | 84 / 10 | 28 / 23 | 64 / 17 | 63 / 11 | 81 / 17 |
| two_row_ce | 67 / 17 | 0.82 | 89% | 47 / 40 | 31 / 21 | 81 / 16 | 77 / 19 | 78 / 17 | 83 / 8 | 27 / 18 | 81 / 20 | 63 / 8 | 78 / 22 |
| two_row_matched | 66 / 10 | 0.86 | 93% | 47 / 33 | 40 / 17 | 77 / 9 | 71 / 10 | 85 / 12 | 82 / 6 | 16 / 11 | 74 / 7 | 59 / 3 | 83 / 9 |
| two_row | 70 / 15 | 0.86 | 92% | 53 / 40 | 39 / 19 | 80 / 12 | 83 / 17 | 82 / 4 | 83 / 11 | 29 / 16 | 81 / 19 | 63 / 7 | 93 / 28 |

Role swap (48 hand-written items: both passages hold the same words, only who-did-what differs). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | agent_patient | direction_prefix | gender_pronoun | negation | number | tense |
|---|---|---|---|---|---|---|---|
| base_HEntailment | 0.51 / 35 | 0.63 / 50 | 0.89 / 88 | 0.47 / 12 | 0.21 / 0 | 0.41 / 12 | 0.59 / 50 |
| base_HebNLI | 0.99 / 100 | 1.00 / 100 | 1.00 / 100 | 0.98 / 100 | 1.00 / 100 | 1.00 / 100 | 0.93 / 100 |
| base_mDeBERTa-XNLI | 0.89 / 92 | 0.89 / 88 | 1.00 / 100 | 0.62 / 62 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| clean_cj_real_pairs | 0.71 / 62 | 0.62 / 35 | 0.96 / 95 | 0.55 / 18 | 0.99 / 100 | 0.96 / 100 | 0.75 / 22 |
| clean_cj | 0.69 / 57 | 0.56 / 25 | 0.94 / 88 | 0.54 / 17 | 0.98 / 96 | 0.98 / 100 | 0.74 / 17 |
| four_row_fluent | 0.68 / 53 | 0.65 / 38 | 0.78 / 54 | 0.54 / 0 | 1.00 / 100 | 0.95 / 92 | 0.72 / 33 |
| four_row | 0.68 / 56 | 0.60 / 29 | 0.95 / 92 | 0.53 / 0 | 1.00 / 100 | 0.98 / 100 | 0.60 / 12 |
| nli_fam_both | 0.99 / 99 | 0.99 / 100 | 1.00 / 100 | 0.98 / 96 | 1.00 / 100 | 1.00 / 100 | 0.98 / 100 |
| nli_fam_generic | 0.99 / 100 | 1.00 / 100 | 1.00 / 100 | 0.89 / 100 | 1.00 / 100 | 1.00 / 100 | 0.92 / 100 |
| nli_fam_hebrew | 0.99 / 97 | 0.99 / 100 | 1.00 / 100 | 0.94 / 83 | 1.00 / 100 | 1.00 / 100 | 0.98 / 96 |
| nli_start | 0.99 / 96 | 1.00 / 100 | 1.00 / 100 | 0.99 / 100 | 1.00 / 100 | 1.00 / 100 | 0.90 / 75 |
| nli_start_two_row | 0.98 / 84 | 1.00 / 100 | 1.00 / 100 | 0.96 / 92 | 1.00 / 100 | 1.00 / 100 | 0.76 / 12 |
| no_margin | 0.66 / 50 | 0.72 / 50 | 0.55 / 25 | 0.54 / 25 | 1.00 / 100 | 0.92 / 88 | 0.52 / 12 |
| no_unrelated | 0.66 / 58 | 0.67 / 38 | 0.80 / 88 | 0.55 / 0 | 1.00 / 100 | 0.94 / 100 | 0.70 / 25 |
| qwen_zero | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 | 0.99 / 100 | 1.00 / 100 | 1.00 / 100 | 1.00 / 100 |
| real_both | 0.74 / 56 | 0.75 / 50 | 0.83 / 88 | 0.57 / 0 | 1.00 / 100 | 1.00 / 100 | 0.75 / 0 |
| two_row_ce | 0.62 / 58 | 0.59 / 25 | 0.73 / 62 | 0.53 / 0 | 1.00 / 100 | 0.79 / 75 | 0.79 / 88 |
| two_row_matched | 0.60 / 48 | 0.63 / 38 | 0.95 / 100 | 0.52 / 0 | 0.95 / 100 | 0.62 / 50 | 0.56 / 0 |
| two_row | 0.61 / 49 | 0.61 / 33 | 0.91 / 92 | 0.53 / 0 | 0.93 / 96 | 0.71 / 71 | 0.60 / 0 |

Two sources on REAL errors (the evidence edited to state the erroneous sentence; means over runs).

| Arm | Items | Two-sources AUC | Preference reverses | All four rows right |
|---|---|---|---|---|
| base_HEntailment | 15 | 0.55 | 47% | 7% |
| base_HebNLI | 15 | 0.56 | 33% | 0% |
| base_mDeBERTa-XNLI | 15 | 0.54 | 33% | 0% |
| clean_cj_real_pairs | 15 | 0.81 | 75% | 31% |
| clean_cj | 15 | 0.70 | 64% | 16% |
| four_row_fluent | 15 | 0.69 | 71% | 11% |
| four_row | 15 | 0.68 | 76% | 16% |
| nli_fam_both | 15 | 0.69 | 53% | 18% |
| nli_fam_generic | 15 | 0.61 | 40% | 0% |
| nli_fam_hebrew | 15 | 0.70 | 64% | 22% |
| nli_start | 15 | 0.69 | 62% | 20% |
| nli_start_two_row | 15 | 0.65 | 44% | 2% |
| no_margin | 15 | 0.69 | 67% | 13% |
| no_unrelated | 15 | 0.67 | 67% | 20% |
| qwen_zero | 15 | 0.69 | 67% | 7% |
| real_both | 15 | 0.73 | 67% | 33% |
| two_row_ce | 15 | 0.68 | 73% | 0% |
| two_row_matched | 15 | 0.64 | 60% | 0% |
| two_row | 15 | 0.64 | 56% | 4% |
