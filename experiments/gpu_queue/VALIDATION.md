# Validation of the five experiments before the server runs (23 Dec 2026, evening)

What was checked, what was found and fixed, and what could not be checked. `validate_data_report.txt` holds the full
output of the data checks.

## Flaws found and fixed

| # | Flaw | Effect if it had run | Fix |
|---|---|---|---|
| 1 | Every training file held 59 articles of the 333 real erroneous summaries (457 rows of `train_B2.csv`), inherited from the released verifier's training file | "Real erroneous summaries flagged", the main outcome, would be measured partly on articles the model saw in training with a faithful summary | Builder now excludes these articles from every file; dataset 6 rebuilt |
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
verifier's rate does not depend on having seen the article: 6.5% on the 93 seen, 7.9% on the 240 unseen.
