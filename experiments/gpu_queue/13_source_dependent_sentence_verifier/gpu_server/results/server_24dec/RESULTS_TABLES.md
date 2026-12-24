| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| base_HEntailment | 1 run | 0.61 | 63 / 62 | 0.51 | 55% | 17% | 62 / 69 | 64 / 55 | 68 / 60 | 0.53 |
| base_HebNLI | 1 run | 0.63 | 54 / 49 | 0.53 | 51% | 23% | 65 / 60 | 43 / 36 | 53 / 47 | 0.55 |
| base_mDeBERTa-XNLI | 1 run | 0.58 | 33 / 29 | 0.53 | 52% | 25% | 38 / 35 | 27 / 23 | 38 / 34 | 0.54 |
| clean_cj | 1 seed | 0.89 | 45 / 28 | 0.63 | 70% | 35% | 50 / 29 | 39 / 27 | 38 / 27 | 0.57 |
| four_row | 3 seeds | 0.89-0.92 | 52 / 34 | 0.61 | 64% | 35% | 58 / 32 | 45 / 36 | 40 / 29 | 0.58 |
| real_pairs | 5 folds | 0.90-0.92 | 43 / 27 | 0.61 | 59% | 30% | 48 / 25 | 39 / 30 | -- | -- |
| real_pairs_s13 | 5 folds | 0.90-0.92 | 51 / 35 | 0.61 | 59% | 33% | 54 / 29 | 48 / 41 | -- | -- |
| real_pairs_s7 | 3 folds | 0.90-0.91 | 39 / 31 | 0.58 | 61% | 30% | 52 / 36 | 28 / 28 | -- | -- |
| two_row | 3 seeds | 0.83-0.84 | 53 / 36 | 0.62 | 72% | 33% | 57 / 31 | 49 / 41 | 39 / 26 | 0.59 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj | 0.95 | 0.81 | 0.60 | 45 / 28 | 0.63 | 70% |
| four_row | 0.94 | 0.87 | 0.56 | 53 / 34 | 0.63 | 67% |
| real_pairs | 0.96 | 0.87 | 0.56 | 66 / 20 | 0.81 | 89% |
| real_pairs_s13 | 0.96 | 0.86 | 0.57 | 68 / 24 | 0.78 | 87% |
| real_pairs_s7 | 0.96 | 0.86 | 0.56 | 69 / 25 | 0.80 | 90% |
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
| clean_cj | 68 / 19 | 0.81 | 84% | 40 / 40 | 52 / 28 | 78 / 13 | 70 / 13 | 83 / 25 | 88 / 17 | 33 / 20 | 72 / 22 | 56 / 12 | 83 / 17 |
| four_row | 68 / 18 | 0.82 | 89% | 53 / 40 | 40 / 28 | 78 / 14 | 81 / 14 | 81 / 18 | 88 / 11 | 27 / 27 | 70 / 19 | 67 / 12 | 69 / 11 |
| real_pairs | 65 / 16 | 0.82 | 89% | 56 / 28 | 46 / 33 | 81 / 11 | 70 / 17 | 77 / 16 | 84 / 7 | 32 / 21 | 60 / 16 | 54 / 13 | 71 / 9 |
| real_pairs_s13 | 67 / 17 | 0.83 | 92% | 56 / 44 | 36 / 30 | 81 / 12 | 77 / 14 | 77 / 15 | 88 / 9 | 28 / 25 | 73 / 16 | 66 / 10 | 72 / 17 |
| real_pairs_s7 | 66 / 15 | 0.84 | 92% | 53 / 47 | 49 / 25 | 78 / 12 | 80 / 14 | 78 / 8 | 83 / 10 | 24 / 27 | 61 / 15 | 60 / 8 | 74 / 11 |
| two_row | 70 / 15 | 0.85 | 93% | 53 / 40 | 39 / 20 | 78 / 12 | 83 / 17 | 82 / 6 | 83 / 11 | 24 / 16 | 83 / 20 | 63 / 8 | 93 / 28 |
