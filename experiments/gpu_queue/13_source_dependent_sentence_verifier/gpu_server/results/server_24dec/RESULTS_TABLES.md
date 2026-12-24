| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| base_HEntailment | 1 run | 0.61 | 63 / 62 | 0.51 | 55% | 17% | 62 / 69 | 64 / 55 | 68 / 60 | 0.53 |
| base_HebNLI | 1 run | 0.63 | 54 / 49 | 0.53 | 51% | 23% | 65 / 60 | 43 / 36 | 53 / 47 | 0.55 |
| base_mDeBERTa-XNLI | 1 run | 0.58 | 33 / 29 | 0.53 | 52% | 25% | 38 / 35 | 27 / 23 | 38 / 34 | 0.54 |
| clean_cj | 3 seeds | 0.89-0.91 | 46 / 28 | 0.63 | 67% | 34% | 52 / 27 | 39 / 29 | 38 / 26 | 0.57 |
| fam_both | 2 seeds | 0.89-0.89 | 40 / 28 | 0.61 | 64% | 34% | 48 / 28 | 32 / 28 | 31 / 21 | 0.57 |
| fam_generic | 2 seeds | 0.80-0.81 | 24 / 18 | 0.55 | 61% | 26% | 23 / 16 | 26 / 22 | 17 / 15 | 0.54 |
| fam_hebrew | 2 seeds | 0.86-0.86 | 47 / 33 | 0.60 | 62% | 34% | 48 / 30 | 45 / 36 | 35 / 25 | 0.56 |
| four_row_keep | 1 seed | 0.90 | 46 / 29 | 0.61 | 63% | 29% | 46 / 25 | 45 / 34 | 36 / 24 | 0.57 |
| four_row | 3 seeds | 0.89-0.92 | 52 / 34 | 0.61 | 64% | 35% | 58 / 32 | 45 / 36 | 40 / 29 | 0.58 |
| no_margin | 1 seed | 0.90 | 50 / 32 | 0.60 | 62% | 32% | 54 / 25 | 45 / 39 | 38 / 26 | 0.57 |
| real_both | 2 folds | 0.89-0.90 | 44 / 28 | 0.60 | 59% | 28% | 60 / 33 | 29 / 24 | 36 / 19 | 0.64 |
| real_pairs | 5 folds | 0.90-0.92 | 43 / 27 | 0.61 | 59% | 30% | 48 / 25 | 39 / 30 | -- | -- |
| real_pairs_s13 | 5 folds | 0.90-0.92 | 51 / 35 | 0.61 | 59% | 33% | 54 / 29 | 48 / 41 | -- | -- |
| real_pairs_s7 | 5 folds | 0.90-0.91 | 39 / 27 | 0.60 | 60% | 30% | 44 / 25 | 34 / 30 | -- | -- |
| real_sent | 3 folds | 0.89-0.90 | 37 / 33 | 0.57 | 56% | 30% | 56 / 44 | 21 / 24 | 31 / 18 | 0.62 |
| two_row_ce | 1 seed | 0.85 | 53 / 36 | 0.61 | 65% | 40% | 60 / 29 | 45 / 43 | 41 / 28 | 0.58 |
| two_row_matched | 1 seed | 0.83 | 47 / 29 | 0.61 | 75% | 29% | 50 / 25 | 43 / 34 | 36 / 25 | 0.58 |
| two_row | 3 seeds | 0.83-0.84 | 53 / 36 | 0.62 | 72% | 33% | 57 / 31 | 49 / 41 | 39 / 26 | 0.59 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj | 0.95 | 0.83 | 0.59 | 46 / 28 | 0.63 | 66% |
| fam_both | 0.94 | 0.85 | 0.57 | 41 / 28 | 0.62 | 65% |
| fam_generic | 0.93 | 0.64 | 0.54 | 21 / 18 | 0.56 | 63% |
| fam_hebrew | 0.87 | 0.89 | 0.55 | 49 / 33 | 0.62 | 66% |
| four_row_keep | 0.95 | 0.84 | 0.56 | 45 / 29 | 0.62 | 68% |
| four_row | 0.94 | 0.87 | 0.56 | 53 / 34 | 0.63 | 67% |
| no_margin | 0.95 | 0.84 | 0.54 | 50 / 32 | 0.62 | 64% |
| real_both | 0.95 | 0.84 | 0.58 | 71 / 32 | 0.75 | 82% |
| real_pairs | 0.96 | 0.87 | 0.56 | 66 / 20 | 0.81 | 89% |
| real_pairs_s13 | 0.96 | 0.86 | 0.57 | 68 / 24 | 0.78 | 87% |
| real_pairs_s7 | 0.96 | 0.86 | 0.56 | 68 / 24 | 0.80 | 89% |
| real_sent | 0.94 | 0.83 | 0.58 | 60 / 41 | 0.64 | 69% |
| two_row_ce | 0.92 | 0.77 | 0.57 | 52 / 36 | 0.62 | 64% |
| two_row_matched | 0.91 | 0.75 | 0.57 | 46 / 29 | 0.61 | 75% |
| two_row | 0.90 | 0.76 | 0.57 | 52 / 36 | 0.62 | 71% |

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
| clean_cj | 68 / 18 | 0.82 | 88% | 47 / 33 | 51 / 31 | 78 / 13 | 71 / 9 | 85 / 21 | 86 / 14 | 36 / 22 | 72 / 20 | 56 / 11 | 74 / 17 |
| fam_both | 58 / 15 | 0.78 | 84% | 60 / 40 | 28 / 28 | 72 / 13 | 72 / 17 | 62 / 10 | 83 / 8 | 23 / 23 | 47 / 14 | 60 / 4 | 58 / 14 |
| fam_generic | 30 / 9 | 0.66 | 72% | 20 / 20 | 12 / 12 | 67 / 11 | 26 / 15 | 17 / 2 | 83 / 6 | 13 / 13 | 8 / 8 | 22 / 4 | 6 / 6 |
| fam_hebrew | 63 / 15 | 0.82 | 90% | 40 / 20 | 44 / 22 | 70 / 9 | 78 / 17 | 83 / 25 | 50 / 2 | 20 / 17 | 75 / 11 | 68 / 10 | 75 / 19 |
| four_row_keep | 65 / 18 | 0.81 | 88% | 80 / 60 | 40 / 28 | 78 / 13 | 70 / 13 | 83 / 29 | 88 / 12 | 20 / 20 | 72 / 22 | 48 / 4 | 72 / 11 |
| four_row | 68 / 18 | 0.82 | 89% | 53 / 40 | 40 / 28 | 78 / 14 | 81 / 14 | 81 / 18 | 88 / 11 | 27 / 27 | 70 / 19 | 67 / 12 | 69 / 11 |
| no_margin | 64 / 18 | 0.82 | 85% | 60 / 60 | 24 / 24 | 78 / 13 | 78 / 17 | 83 / 25 | 88 / 8 | 33 / 20 | 67 / 22 | 40 / 4 | 83 / 17 |
| real_both | 64 / 16 | 0.81 | 88% | 50 / 40 | 28 / 24 | 83 / 7 | 76 / 24 | 73 / 17 | 88 / 8 | 33 / 20 | 58 / 22 | 58 / 10 | 72 / 14 |
| real_pairs | 65 / 16 | 0.82 | 89% | 56 / 28 | 46 / 33 | 81 / 11 | 70 / 17 | 77 / 16 | 84 / 7 | 32 / 21 | 60 / 16 | 54 / 13 | 71 / 9 |
| real_pairs_s13 | 67 / 17 | 0.83 | 92% | 56 / 44 | 36 / 30 | 81 / 12 | 77 / 14 | 77 / 15 | 88 / 9 | 28 / 25 | 73 / 16 | 66 / 10 | 72 / 17 |
| real_pairs_s7 | 66 / 16 | 0.83 | 91% | 48 / 44 | 47 / 26 | 80 / 13 | 78 / 17 | 77 / 12 | 84 / 10 | 25 / 24 | 64 / 13 | 60 / 7 | 72 / 12 |
| real_sent | 64 / 16 | 0.82 | 88% | 53 / 40 | 33 / 27 | 80 / 13 | 75 / 16 | 74 / 18 | 83 / 7 | 29 / 20 | 61 / 17 | 59 / 11 | 80 / 17 |
| two_row_ce | 66 / 16 | 0.83 | 86% | 60 / 40 | 44 / 28 | 83 / 22 | 65 / 13 | 75 / 17 | 83 / 4 | 33 / 20 | 83 / 17 | 52 / 0 | 78 / 22 |
| two_row_matched | 68 / 12 | 0.85 | 92% | 60 / 40 | 48 / 24 | 78 / 9 | 78 / 13 | 83 / 17 | 79 / 0 | 13 / 13 | 72 / 17 | 56 / 4 | 89 / 11 |
| two_row | 70 / 15 | 0.85 | 93% | 53 / 40 | 39 / 20 | 78 / 12 | 83 / 17 | 82 / 6 | 83 / 11 | 24 / 16 | 83 / 20 | 63 / 8 | 93 / 28 |
