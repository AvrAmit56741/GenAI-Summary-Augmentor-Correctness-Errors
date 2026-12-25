| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 seeds | 0.90-0.91 | 33 / 22 | 0.62 | 68% | 31% | 41 / 22 | 23 / 22 | 33 / 24 | 0.55 |

| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |
|---|---|---|---|---|---|---|
| clean_cj | 0.96 | 0.84 | 0.57 | 35 / 22 | 0.63 | 72% |

Controls (means over the runs of an arm; for fold arms the real pairs include the training folds, so read them on the seed arms). Name, number and negation edits cannot break agreement in the edited evidence. Same evidence: the erroneous and the corrected sentence are both scored against the evidence of the corrected one.

Seed arms pool their seeds (rates are means over seeds). Fold arms use, for each item, the model that did not train on its article.
Err flagged when 20% of corr are: the threshold is moved so that every row flags 20% of the corrected sentences, which makes models with different score scales comparable (the 0.5 threshold does not, especially for the untrained baselines).
Pairs: 92 sentence pairs of 88 real errors, flagged = P(supported) < 0.5. Sentences: recorded-error sentences against the other sentences of the same real summaries (before screening).
The split into families is the authors' own reading and has no human check.

One wrong word in a faithful sentence: share (%) of the edited / the faithful sentences flagged, by kind of edit (means over runs).

| Arm | All | AUC | Edited below faithful | construct | definiteness | entity | gender | letter_swap | number_digit | prefix | pronoun_suffix | root_pattern | tense |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 69 / 13 | 0.85 | 89% | 20 / 7 | 33 / 17 | 84 / 23 | 78 / 4 | 85 / 11 | 88 / 0 | 40 / 24 | 69 / 19 | 67 / 13 | 85 / 11 |

Role swap (48 hand-written items: both passages hold the same words, only who-did-what differs). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | agent_patient | direction_prefix | gender_pronoun | negation | number | tense |
|---|---|---|---|---|---|---|---|
| clean_cj | 0.66 / 53 | 0.60 / 33 | 0.90 / 83 | 0.53 / 25 | 0.88 / 58 | 0.80 / 83 | 0.74 / 38 |

Two sources on REAL errors (the evidence edited to state the erroneous sentence; means over runs).

| Arm | Items | Two-sources AUC | Preference reverses | All four rows right |
|---|---|---|---|---|
| clean_cj | 22 | 0.73 | 61% | 23% |

Misleading overlap (48 hand-written items: the evidence says the fact in other words, and a distractor holds the word of the unsupported sentence, so word matching favours the wrong one). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.

| Arm | All | gender | negation | number | tense |
|---|---|---|---|---|---|
| clean_cj | 0.54 / 48 | 0.79 / 86 | 0.17 / 0 | 0.78 / 78 | 0.48 / 28 |

Second real-pair test (87 pairs from all 15 LLMs, 42 from the newer ones; corrections accepted by two blinded LLM judges). Means over runs.

| Arm | AUC | Erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC newer LLMs | AUC older LLMs |
|---|---|---|---|---|---|---|
| clean_cj | 0.597 | 33% / 20% | 64% | 23% | 0.62 | 0.58 |

Selected real pairs (81 errors, 28 from the newer LLMs, chosen by reading without model scores: clear factual error of an injected family, no typos or weak differences, at most two per article). Scores are means over the seeds of an arm; the interval is a bootstrap over pairs.

| Arm | Runs | AUC, all 175 errors | AUC, selected | Selected: erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC selected, newer LLMs | AUC selected, older LLMs | AUC, not selected |
|---|---|---|---|---|---|---|---|---|---|
| clean_cj | 3 | 0.612 | 0.644 [0.58, 0.71] | 34% / 20% | 71% | 32% | 0.65 | 0.64 | 0.59 |
