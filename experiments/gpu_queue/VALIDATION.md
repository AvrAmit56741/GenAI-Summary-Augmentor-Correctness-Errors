# Validation of the five experiments before the server runs (23 Dec 2026, evening)

What was checked, what was found and fixed, and what could not be checked. `validate_data_report.txt` holds the full
output of the data checks.

## Flaws found and fixed

| # | Flaw | Effect if it had run | Fix |
|---|---|---|---|
| 1 | Every training file held 59 articles of the 333 real erroneous summaries (74 when whitespace differences are ignored; see the third pass) (457 rows of `train_B2.csv`), inherited from the released verifier's training file | "Real erroneous summaries flagged", the main outcome, would be measured partly on articles the model saw in training with a faithful summary | Builder now excludes these articles from every file; dataset 6 rebuilt |
| 2 | 103 dense rows of `validation_pairs.csv` sat on 62 articles of the held-out file; 3 training articles were in the validation file | Checkpoint selection would touch held-out articles | Builder now draws those rows from other articles |
| 3 | The pairwise script picked its saved checkpoint on pairs of the held-out file | The held-out numbers of experiments 4 and 5 would be selected on themselves | Selection now uses `validation_pairs.csv`; the script no longer reads the held-out file |
| 4 | `PW_HELD=100` gave only 40 pairs per level (a cap inside the sampling) | Noisier checkpoint selection than documented | Fixed; 100 per level |
| 5 | Second-design settings used batch 2 and left padding to 4,096 tokens on | Out of memory on 24 GB cards, as in the first design | Batch 1 with accumulation 16, `--pad_to_max_length False` |
| 6 | Pairwise script truncated at 3,072 tokens (a Mac limit); 201 training pairs are longer | Those pairs would lose the end of the article | `PW_MAXLEN=4096` in the server run scripts |
| 7 | Ablation stage 1 judged the Hebrew-specific arm on all pairs, including generic errors it never sees | The ablation could be blocked for the wrong reason | Stage 1 now uses one-error Hebrew-specific pairs |
| 8 | The token-level head never received the encoder output (the classifier calls its encoder in a way that skips hooks) | Experiment 5 would crash at the first step | Encoder call wrapped; rehearsed |
| 9 | The result tables compared only runs named B1 and B2 with the released verifier | No comparison rows for R0 to R3, PW, TK | Every run is now compared with the released verifier |
| 10 | Real-error rate of the released verifier and of R0 to R3 includes 93 summaries on training articles | Unfair comparison with the new models | The test now also reports the rate on articles outside the released training file |

## Second pass (same night)

| # | Finding | Fix |
|---|---|---|
| 11 | The paired measure can be gamed on inserted negation without the article: a summary-only n-gram classifier scores the copy below its original in 75% of one-error negation pairs (generic 6%, Hebrew-specific 2%); negation is 30% of the held-out one-error pairs | Result tables now have the groups `all_no_negation` and `k1_no_negation`; the retraining's stage-1 rule and the comparisons with the released verifier use them |
| 12 | A model that flags more of everything looks better on real errors at threshold 0.5 (seen in the pilot) | New script `exp_real_errors_matched_fpr.py`; required for every experiment |
| 13 | The ablation's evaluation did not run the real-error and source-use tests on its nine models | `./run.sh full` in experiment 2 runs the common evaluation on them |
| 14 | Stage 1 of the retraining requires AUC 0.95 on the dense test split, while its file has only 1,500 dense rows | Kept as written before the runs; the risk and the manual override are now stated in the README |

Checked and found clean in the second pass: no copy differs from its original only in punctuation or whitespace; no
double spaces or other splice marks; every copy is made from a reference summary that is itself a faithful row.

Local learning gate for experiments 2 and 3 (their one untested risk: on 23 Dec the base encoder did not learn
one-error pairs from 240 pairs with cross-entropy): the real training script and second-design settings on 1,367
rows of `train_B1.csv` (300 pairs with one to four errors, their originals, dense and Natural rows), 3 epochs, on the
Mac. Result in `docs/experiments.md` when it finishes. A pass is strong evidence that the design learns; a fail at this
size does not prove the full-size run fails.

## Third pass: experiments 6, 7 and 8 added (23 Dec, late)

| # | Finding | Fix |
|---|---|---|
| 15 | The seen-article count was too low. Matching article text exactly finds 59 real-error articles in the released training file; ignoring whitespace differences finds 74 (128 of the 333 summaries, not 93) | `exp_acceptance_tests.py` and `exp_real_errors_matched_fpr.py` now normalise whitespace. Corrected result: the released verifier flags 4.7% of the 128 seen and 9.3% of the 205 unseen (older unseen 11.6%, newer unseen 0%). Dataset 6 was already built with normalised matching and has no such article |
| 16 | A first clean validation file for experiments 7 and 8 kept only 89 Hebrew-article rows (16 unfaithful), too few to choose a checkpoint, because dataset 6's validation articles were removed from it | Those articles are selection data in dataset 6 too, so they stay: 496 Hebrew-article validation rows (344 / 152) |
| 17 | With the released settings unchanged, the Hebrew-article-only arm would train for 485 steps, all of them inside the 500-step warm-up (the flaw of two earlier runs) | Every arm of experiments 7 and 8 runs a fixed 1,140 optimizer steps (the released run had 1,139) with the same warm-up |
| 18 | The pairwise pilot flags 6.1% of the benchmark's faithful summaries (references 8.6%, paraphrases 5.6%, back-translations 4.2%; released 0.5%) and nothing in experiments 4 to 6 addressed it | `PW_FAITHFUL` in the training script; arms `PWF` (experiment 4), `SPWF` and `STKPWF` (experiment 6) |
| 19 | A model starting from the base encoder scores everything near 0.5 at first, so the gate at step 400 of experiments 4 and 5 could stop a healthy run | Experiment 6 has its gate at step 2,000 (500 updates, after the warm-up of 300) and refuses to package a run without a saved model |
| 20 | The Mac's disk filled up during the rehearsals (tiny models of earlier rehearsals, 55 GB) and one copy step failed | My rehearsal models deleted; the step was repeated and passed. On the server: each run of experiments 4 to 6 keeps two copies of the model (about 3 GB), each run of 7 and 8 one model and one checkpoint |

Checks of the third pass:

- `validate_data.py` now covers dataset 7 and the faithful-replay rows: 171 PASS, 0 FAIL. Among them: no training or
  validation row of dataset 7 on an article of the real erroneous summaries, the benchmark, the released test split or
  dataset 6's held-out pairs; train and validation share no article; `train_CI` + `train_CN` = `train_CJ`; every row
  of `train_CJ` is a row of the released training file; every removed row is on an evaluation article.
- The Hebrew-article rows keep their label balance after cleaning (faithful share 0.419 before, 0.421 after); the rows
  removed are mostly Israel Hayom (3,745 to 3,292), the source of the real-error articles.
- Rehearsals at tiny size on the CPU, all completed: `7_single_part_training/run.sh CI 42` and
  `8_released_recipe_clean_seeds/run.sh CJ 7` (the real settings file with `--max_steps` overridden; the step limit is
  honoured), their evaluation and both result tables; `6_from_scratch_pairwise_token/run.sh` arms `SCE` and `STKPWF`
  from the base encoder (margin, faithful replay and token loss together), packaging, evaluation and tables.
- The full-size evaluation rehearsal on the pilot model finished: every step of the common evaluation ran end to end
  on a real model and both tables were written. New numbers from it for the pilot (released in parentheses):
  Injected AUC with another article 0.949 (0.960) and with no article 0.946 (0.946); flagged at one edit at 5% false
  alarms 30.3% (17.9%). So the wrong-article term of the pairwise loss did not make the pilot depend on the article
  on Injected. Experiment 6 uses the same term from the base encoder; read its wrong-article AUC first.

Not verified for 6 to 8: run time and memory on the server; whether a from-scratch model with only 1,500 dense
negatives reaches 0.95 on the benchmark's Injected part (experiment 6 states this risk); the learning gate of
experiment 6 on the Mac (base encoder, margin loss and faithful replay, 300 pairs, 3 epochs) was started after the
gate of experiments 2 and 3 and its result is added to `docs/experiments.md` when it ends.

## Fourth pass: all eight experiments re-read against the code (23 Dec, night)

| # | Finding | Fix |
|---|---|---|
| 21 | Every scoring script cut inputs at 3,072 tokens (the Mac's limit) while the models train with 4,096. Affected: 13 of 1,304 held-out rows, 24 of 4,024 benchmark pairs (all Injected), 14 of the 333 real summaries | `EVAL_MAXLEN` in the six scoring scripts; `run_evaluation.sh` sets 4,096 unless told otherwise. Do not mix the two limits in one results folder |
| 22 | Time of the Hebrew-article-only arm of experiment 7 was given as 2.5 hours. Its rows are long articles (median 1,547 tokens against 321 for a translated row), about twice the tokens of the joint run | README: about 5 hours for `CI`, 1 hour for `CN` |
| 23 | Experiment 6 picks its saved model by paired AUC on validation pairs only | Stated in its README: benchmark AUC and false alarms of the saved model must be read from the evaluation |

Checked against the code and found correct: all scoring scripts read the faithful probability at index 1, which is
also what the pairwise script trains from the base encoder (no label-name lookup can flip it; `exp_mfact_he.py` falls
back to index 1); the four arms of experiment 6 draw their pairs, order and wrong articles from one generator seeded
by the seed only, so they differ in loss terms alone; no row of dataset 7 or of the released test split is longer than
4,096 tokens; all nine `run.sh` files and all changed Python files parse.

## Experiment 9 added: training on real errors (23 Dec, night)

Why: none of experiments 1 to 8 trains on a real LLM error, so none can be expected to produce a model that detects
them. Experiment 9 trains on the 88 real error/correction pairs with five folds by article.

Flaws found while building it:

| # | Finding | Fix |
|---|---|---|
| 24 | 66 of the 88 corrected summaries still contain one or two other recorded errors; labelling them faithful would teach the wrong thing | Those pairs get the margin term only; the label "faithful" is used for the 22 pairs whose summary has no other recorded error |
| 25 | Two article ids are stored with two slightly different texts; folds by text could put one article in two folds | Folds are by article id; checked that no text is in two folds |
| 26 | Scoring a summary with no article failed when the summary alone is longer than the token limit | The evaluation script falls back to cutting the summary |
| 27 | Choosing the saved model on injected validation pairs, or stopping at a gate, would let something other than the real pairs decide the model | No gate and no selection: the model after the last step is evaluated |
| 28 | Corrections were written by an LLM, so a model can learn what a corrected sentence looks like | Two controls in the evaluation: the same pairs with no article, and a summary-only n-gram classifier trained on the other folds |

Checks: `validate_data.py` 180 PASS, 0 FAIL (nine new checks on dataset 8: every erroneous summary is one of the
333, folds by article, pairs and folds agree, no article of the pairs or the 333 in `train_B2.csv`, every correction
changes at least one word, median 2). Rehearsal at tiny size on the CPU: arms `RPI`, `RP` and `INJ` trained and
packaged; wrong arguments are refused; the evaluation wrote its tables with a partial arm marked as partial.

Local GPU test: arm `RPI`, fold 3 (18 test pairs, 8 of them with no other recorded error) at full recipe on the Mac,
with the pilot of experiment 4 standing in for the `INJ` control (the pilot's training data still held real-error
articles, without their LLM summaries). Started after the two learning gates; result in `docs/experiments.md`.

## Fifth pass: designs compared with the runs that succeeded (23 Dec, night)

Sources read: `results/training/all_runs_summary.csv` and its README (R0 to R3), the diagnosis of the failed
first-design ablation, the pilot's training log, and tonight's learning gate.

What the record shows:

- The released recipe learns late: R0 had accuracy 0.82 at step 500 (8,000 examples) and 0.97 at step 1,000 (16,000).
- Cross-entropy from the base encoder on sparse errors: no run learned the edit (first-design A1 and A2: 0% of pairs
  scored lower by more than 0.05; R3 accuracy 0.68). R1 and R2 are unscored on pairs.
- Pairwise margin from the released verifier: learned the edit in 1,200 steps (pilot).

| # | Finding | Fix |
|---|---|---|
| 29 | The ablation's cross-entropy files keep the "dominated by easy rows" flaw recorded for the first design: 66% Natural rows, 13% sparse negatives (first design: 63% and 15%) | Pairwise arms `PA1`, `PA2`, `PA3` in experiment 2: same pairs, the recipe that learned; `PW_TRAIN_FILE` in the script; arm-against-arm rows in the result table |
| 30 | In `PW` each step has 1.5 faithful examples against 2.75 unfaithful ones; this explains the pilot's false alarms | `PWF` (2.5 against 2.75) is now the primary arm of experiment 4 |
| 31 | No experiment combined clean data with a starting point that already has the dense skill | Arm `CPWF` in experiment 6: starts from `CJ` of experiment 8 |
| 32 | From-scratch arms of experiment 6 saw 3,000 dense negatives over the run; the released run saw 4,784 | A dense negative every second step for those arms (6,000) |
| 33 | The learning gates I ran on the Mac were too small to tell anything: about 4,000 examples, while the released recipe needs about 16,000 before the easier dense task is learned. Result of the gate for experiments 2 and 3 at step 600 of 1,026: accuracy 0.64, paired AUC 0.51 | The planned gate for experiment 6 (900 steps) was cancelled and replaced by a quarter-size run (3,000 steps, about 16,000 examples) in the night queue |
| 34 | Nothing in the training log showed a model starting to reject faithful summaries | `faithful_flagged` and `natural_accuracy` on validation rows in every report (logged only) |
| 35 | Experiment 3's chance of success was not stated | Stated in its README with the evidence; experiment 1 (R1 on pairs) is to be read first |

Rehearsed at tiny size after these changes: `2_ablation_generic_vs_morph/run.sh pairwise PA2 42` and
`6_from_scratch_pairwise_token/run.sh CPWF 42` (both completed; `CPWF` without `CLEAN_INIT` is refused). Checked: the
three A files give 2,000 pairs each, all generic / none generic / mixed, and every original is a faithful row of
`train_B2.csv`.

Night queue on the Mac (results go to `docs/experiments.md`): experiment 9 arm `RPI` fold 3 with its evaluation, then
experiment 6 arm `SPWF` from the base encoder at quarter size.

## Checks that passed

Data (`validate_data.py`, 0 failures after the rebuild):
- labels agree with the construction in every file; no pair has two labels;
- every copy with one to four errors names its faithful original, and that original is a faithful row of the same file on the same article;
- changed words grow with the number of errors (median 1, 2, 4, 5); no copy changes more than 30 words; copy length within 3% of the original;
- the three ablation arms share their faithful and Natural rows exactly; A1 has only generic families, A2 none;
- no article shared between training, validation pairs, held-out file, benchmark, released test split and the real erroneous summaries;
- wrong-article rows pair a faithful summary with another article;
- no pair exceeds 4,096 tokens;
- a summary-only n-gram classifier reaches AUC 0.64 on held-out one-error pairs, so the held-out file is not solved by wording alone (the benchmark's Injected part: 0.845).

Token labels of experiment 5 (600 training pairs): every pair has at least one marked token; marked tokens grow with
the number of errors (median 1, 3, 4, 5); the marked tokens are the edited words in the examples read; the summary's
tokens inside a pair equal its stand-alone tokens in 200 of 200 pairs, which the diff relies on.

Code, run at tiny size on this Mac:
- experiments 2 and 3: the training script with the second-design settings on small copies of the real files:
  training, paired metric, checkpoint selection by paired AUC, saving and prediction all complete (both launchers);
- experiments 4 and 5: `run.sh` for arms PW, TK and TKPW from training to a model folder that reloads as a classifier;
- evaluation: `run_evaluation.sh` in quick mode on those models with a 108-row sample of the held-out file, then both
  result tables, with run names PW and TKPW; no stage-1 flag is written in a rehearsal.

## Still running or not checked

- The full evaluation (benchmark, edit curve, two-source test, article dependence, real erroneous summaries) on the
  Mac pilot model: started 20:35 on 23 Dec; several hours on the Mac. It is the end-to-end rehearsal of experiment 1's
  chain.
- Speed and memory on the server's GPUs: not measurable here. The time estimates in the READMEs are estimates.
- Experiment 1 depends on the six model folders on the server having the expected names and an `all_results.json`.
- The 88 corrected real-error pairs are not part of the common evaluation.

## Pilot result that sets the expectation for experiment 4

Mac pilot (600 pairs, 2 epochs, one seed, from the released verifier; trained on the data before the rebuild, so 59
real-error articles were in its training data, and its saved checkpoint was picked on held-out pairs):

| Measure | Released | Pilot |
|---|---|---|
| Benchmark AUC, Injected / Natural | 0.995 / 0.995 | 0.997 / 0.994 |
| Faithful Injected summaries flagged | 0.5% | 6.1% |
| Real erroneous summaries flagged (333) | 7.5% | 19.5% |
| of them, newer models (68) | 1.5% | 20.6% |
| Gemini set: erroneous flagged / clean flagged | 0 of 10 / 0 of 32 | 3 of 10 / 5 of 32 |
| Copy scored below its original, one / two / three / four errors (150 pairs each) | 31 / 53 / 71 / 78% | 52 / 75 / 86 / 94% |
| Held-out faithful summaries flagged (105) | 0% | 9.5% |
| Two-source test AUC | 0.556 | 0.593 |

Reading: the pairwise loss raises detection of sparse errors and of real errors without lowering the benchmark AUC,
and it also raises false alarms on faithful summaries from near 0 to 6 to 10%. Experiment 4 must therefore be read
with the false-alarm rate beside every detection rate.

Checked the same night at a matched false-alarm rate (`paper/results/eval/exp_real_errors_matched_fpr.py`): with each
model's threshold set to 5% false alarms on faithful Injected summaries, the released verifier flags 18.0% of the real
erroneous summaries and the pilot 18.3%; with the threshold set on the 209 human references, 11.1% and 15.0%. So most
of the pilot's rise at threshold 0.5 is a moved operating point. **Experiments 1 to 5 must report real errors at a
matched false-alarm rate with this script, not only at threshold 0.5.** The same check shows that the released
verifier's rate does not depend on having seen the article: 4.7% on the 128 seen, 9.3% on the 205 unseen (corrected in the third pass; first reported as 6.5% of 93 and 7.9% of 240).

## Sixth pass (23 Dec 2026, late night): experiments 10 to 12 and the real pairs in the common evaluation

What was missing, found on the user's request to recheck the plan: the 88 real pairs were not in the evaluation of
experiments 1 to 8; no baseline, open judge or summary-only encoder was scored on the real errors; and all nine
experiments kept the same model (the encoder) and the same unit (the whole summary).

| # | Finding | Action |
|---|---|---|
| 36 | The common evaluation did not score the 88 real pairs | Added to `exp_acceptance_tests.py` and to the acceptance table (two rows). Tested on the pilot from its cached scores |
| 37 | First reading on the pilot (injected pairs only): erroneous summary below its correction by more than 0.05 in 5.7% of 88, by any margin in 56.8%; erroneous flagged 23.9%, corrections flagged 22.7% | Recorded: the pilot's rise on real summaries is not tied to the error. Supports running 9, 10 and 12 |
| 38 | Sentence data for experiment 10: every one of the 88 real pairs yields a changed sentence (92 sentence pairs); 3,991 of 4,000 injected summary pairs do (9,947 sentence pairs; the number of changed sentences equals the number of errors) | Dataset 9 with builder and six checks in `validate_data.py` (186 PASS, 0 FAIL) |
| 39 | Lowest-sentence scoring favours long summaries: real summaries have a median of 14 scored sentences, faithful references 9. In the tiny rehearsal the released verifier flagged 9 of 10 real summaries and 1 of 3 references | Stated as the first risk in the README of experiment 10; the paired measures and the 22 clean corrected summaries are the controls |
| 40 | With transformers 5.27 the released verifier returned NaN for every score (81 of 81 in the rehearsal), silently reported as 0 | The evaluation now stops on a score that is not a number. Experiment 12 retested with transformers 4.53.3 and peft 0.22.0: training, saving, loading and evaluation run with the encoder in the same table |
| 41 | Article length in the LLM's tokens: median 2,369, 2 of 209 real articles over 6,144; "yes" and "no" are single, different first tokens | Article limit 6,144 for experiment 12 |
| 42 | The LLM arm computed the vocabulary projection for every position | Projected for the last position only |

Rehearsals on the Mac at tiny size, all end to end: experiment 10 arm `SRPI` fold 0 (85 pairs, 1 epoch) and its
evaluation with both scorings; experiment 12 arms `LZS` and `LRPI` fold 0 (16 and 12 steps) and the evaluation, in
two library versions; experiment 11 `baselines` (HEntailment) and `judges`. Experiment 11 `summary-only` runs at full
size on the Mac. Not rehearsed: a larger LLM base; experiment 12 at full article length.

## Mac results of 24 Dec 2026

Details and tables: `docs/experiments.md`, section 42.

- Summary-only encoder (experiment 11, arm `CS`): AUC 0.996 on Injected and 0.963 on Natural without the article;
  69.5% on the held-out injected pairs (released 65.0%). Consequence for experiments 2 to 6: a gain on the paired
  measure counts only if it exceeds the summary-only model's value on the same pairs.
- Experiment 9, arm `RPI`, fold 3: 0 of 18 unseen real pairs separated by more than 0.05; corrections flagged as
  often as errors (33.3%). Benchmark unharmed.
- Experiment 6, arm `SPWF`, quarter size: stopped by the learning gate (paired AUC 0.50 at step 1,500).
- Finding 43: `evaluate_real_cv.py` printed the full n for an arm with missing folds. Fixed: such cells show `(n=...)`.

## Experiment 13 (24 Dec 2026)

Source-dependent sentence verifier; details in `13_source_dependent_sentence_verifier/README.md` and
`docs/experiments.md`, section 43. Checks made: no training article is an article of the real erroneous summaries
(0 of 515); the real errors took no part in training or checkpoint choice; the summary-only shortcut is removed by
construction in the four-row items (the faithful sentence without evidence is rejected); smoke test of the fold code.
Not yet done: other seeds, out-of-fold runs, whole-summary scoring, a rerun of the repository copies of the scripts.
