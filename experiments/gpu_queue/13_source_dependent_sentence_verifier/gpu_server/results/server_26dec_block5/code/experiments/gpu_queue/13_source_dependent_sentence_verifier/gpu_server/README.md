# Experiment 13 on a GPU: the runs the reviews ask for

One script, `run.sh`, runs every arm of the source-dependent sentence verifier (`../train.py`) and collects the results.
Written on 24 Dec 2026. Tested on the Mac with a 20-step run (`./run.sh smoke`) and with the collector on the runs that
already exist. Every encoder arm was also run for a few steps on a data sample on 24 Dec (second validation pass).

## Requirements before starting on the server (updated 24 Dec, evening)

The code changed several times on 24 Dec after the first server run started (14:41). A run from an older copy lacks the
controls, the one-wrong-word test and the summary-level score, and still holds the base-encoder runs that do not learn.

1. **Use the current code.** `git pull` on branch `updatev1`; the last commit must be `0f3b0f7` or later.
2. **Rebuild the data.** `./run.sh prepare`. It must end with three extra lines: 92 real pairs with articles, 201 faithful
   summaries (1,962 sentences) and 200 single edits. If one of them prints "failed", only that test is skipped.
3. **Set both checkpoints.** `RELEASED=<folder of NLI-hebrew-binary-correctness-metric>` and
   `CLEAN=<folder of verifier_CJ_seed42>`. Without `CLEAN` the clean-start runs are skipped with a warning.
4. **Delete the output folders of runs that finished from older code** (for example `outputs/four_row_seed42`,
   `outputs/real_pairs_fold*`, `outputs/base_*`). The queue skips a run that has a `done` file, so an old run would stay
   without the new tests.
5. **Smoke test first.** `./run.sh smoke` must end with "done"; before the Qwen arms also `./run.sh smoke_qwen`.
6. **Start the queue.** `./run.sh queue all`. A failed run does not stop the queue.
7. **Check each run's `console.log`.** It starts with `labels of the start checkpoint`. No line
   `WARNING: before training the start checkpoint scores injected sentences ABOVE faithful ones` may follow; if it does
   (most likely in a `clean_cj` run), stop: the checkpoint's class order is reversed.
8. **Give the GPU to this folder first.** The older whole-summary runs (experiments 2, 4 and 9) answer questions the
   reviews no longer ask; the reviews of the current paper ask for the runs of this folder.
9. **When it ends, push `results/`.** `RESULTS.md`, `SUMMARY_LEVEL.md`, `RETRIEVAL.md`, and the `outputs/*/log.jsonl` and
   score CSV files (no weights).

## Added on 24 Dec, late evening: runs for the remaining review points

All of these are in `./run.sh queue all`; each can also be run alone.

| Arm or command | Review point it answers | Runs |
|---|---|---|
| `nli_start`, `nli_start_two_row` | "Source dependence may be word matching" and "the start checkpoint saw test articles". Four-row (and two-row) training from a Hebrew NLI model on the same encoder (`ronke21/hebnli-neodictabert`, set `NLI=` for another). Its entailment class is read as "supported" and the other two together as "not supported" (`ENTAIL_INDEX`). It never saw the benchmark, the injected data or the real-error articles. | 3 seeds each |
| `nli_fam_generic`, `nli_fam_hebrew`, `nli_fam_both` | "Isolate the morphology-aware injection from a start with no previous exposure to it." The family comparison from the NLI start; `fam_*` starts from the released verifier, which was trained on injected data. | 3 seeds each |
| `./run.sh fluent`, then `four_row_fluent` | "Word replacement may break agreement in the edited evidence." An LLM repairs only grammar errors in the edited passages (`make_fluent_evidence.py`; a repair is kept only if the injected words stay, no faithful word returns, no other script appears and at most six words change). Read `fluent_sample_to_read.csv` (40 repairs) before using the result. | 3 seeds |
| Role-swap test (`../build_role_swap_test.py`, built by `prepare`) | "A test that word matching cannot solve." 48 hand-written items in six kinds; both passages hold the same words and only who-did-what differs. Scored at the end of every run and by `./run.sh baselines` (`role_swap` in `log.jsonl`, table in `RESULTS.md`). | every run |
| Oracle row in `./run.sh retrieval` | "Gold evidence, independent of retrieval." The evidence of the corrected sentence, forced to hold a corrected word, read by both versions. | 1 |

Before starting: `git pull`, then `./run.sh prepare` (it now also prints the role-swap line: 48 items). Runs that finished
before this commit have no role-swap result; to get it for `four_row`, `two_row` and `clean_cj`, delete their output folders
(their earlier results are kept in `results/server_24dec/`). Delete `results/RETRIEVAL.md`'s run by calling
`./run.sh retrieval` again: `four_row_keep` is already trained, so only the scoring runs.

First local results (Mac, 24 Dec): on the role-swap test the released verifier reaches an AUC of 0.42, the three four-row
models 0.65-0.71, HEntailment 0.51 and HebNLI 0.99. This is why `nli_start` exists.

Gate run of `nli_start` on the Mac (seed 42, 3,000 steps; one seed, to be confirmed by the three seeds here): two-sources AUC
0.63 before training and 0.91 after (Hebrew-specific edits 0.56 and 0.86), all four rows right 59%, real pairs AUC 0.53 and
0.64 (45 / 28% of the erroneous / corrected sentences flagged), one wrong word 0.84, and the role-swap test stays at 0.99.

The two-sources test on real errors (`../build_real_four_row_test.py`, built by `prepare`; `real_four_row` in `log.jsonl`)
edits the evidence of a real pair so that it states the erroneous sentence. Only 15 of the 92 pairs qualify (the corrected
words must stand in the evidence), so read it as an indication: released verifier 0.59, four-row models 0.66-0.69 (Mac).

## What each arm answers

| Priority | Arm (`./run.sh <arm> <seed or fold>`) | Question from the reviews | Runs |
|---|---|---|---|
| 1 | `four_row`, `two_row` | Is the gain caused by the four-row counterfactual items, or only by reading one sentence with short evidence? `two_row` is the same run without the rows that use the edited evidence. | 3 seeds each |
| 2 | `two_row_matched` | The same ablation with 4,760 steps, so that it trains on as many rows as `four_row` (a four-row item gives four rows, the ablation two). | 3 seeds |
| 2 | `no_margin`, `no_unrelated` | What the other two parts of the training add: the ranking loss between the rows of an item, and the rows with unrelated evidence. Each arm removes one. | 3 seeds each |
| 2 | `./run.sh baselines` | Is the gain only from the shorter input? HEntailment, HebNLI and a multilingual NLI model get exactly the same three evidence sentences and sentence, with no training. They appear in the result table as `base_<name>`. | 1 run each |
| 2 | `clean_base` | The main runs start from the released verifier, whose training data held 74 articles of the real erroneous summaries. Same training from the base encoder, which saw none. | 3 seeds |
| 2 | `clean_cj` | The same from the clean-data whole-summary checkpoint of experiment 8 (`CJ_seed42`), with the main settings. Needs `CLEAN=<path>`. | 3 seeds |
| 3 | `fam_generic`, `fam_hebrew`, `fam_both` | Does the Hebrew-specific part of the injected data matter? Training items whose edits are all from the 9 cross-lingual families, all from the Hebrew-specific ones, or half of each; 400 four-row and 500 two-row distinct items in every arm. | 3 seeds each |
| 4 | `real_pairs`, `real_sent`, `real_both` | Real errors of other articles added to training (pairs, single sentences, both), five folds; each real item is scored by the model that did not train on its article. | 5 folds each |
| 4 | `clean_cj_real_pairs` | The headline real-pairs result from the clean start. | 5 folds |
| 5 | `real_pairs` with `SEED=13` and `SEED=7` | Two more seeds of the runs with real pairs (rows `real_pairs_s13`, `real_pairs_s7`). | 5 folds each |
| 5 | `./run.sh reworded` | Does the verifier need the exact words of the article? An LLM rewrites the evidence of the held-out four-row items and of the real pairs in other words; the verifier is scored on both versions, and separately on the items whose key words are no longer verbatim. **A Hebrew reader must check `data/reworded_sample_to_read.csv` first**: the LLM may change a fact while rewording. Result in `results/REWORDED.md`. | 1 run |
| 2 | `evidence_only` | Could the edited evidence be recognised by itself (broken agreement after the word replacement)? A classifier is trained to tell the evidence from its edited copy with no sentence. Read `evidence_only_original_above_edited_auc` and `evidence_only_by_edit` on the held-out items: near 0.5 means the edit leaves no trace; high on Hebrew-specific edits and near 0.5 on names and numbers would point to broken agreement. | 1 seed |
| 5 | `./run.sh retrieval` | Does better retrieval raise detection on the real pairs? The evidence is retrieved with a dense retriever (BGE-M3; set `DENSE=`) and with dense and lexical ranks combined; no training. Result in `results/RETRIEVAL.md`. Needs `data/real_pairs_articles.csv` (in the data bundle). | 1 run |
| 5 | `./run.sh speed` | Sentences per second and peak GPU memory of the encoder and of Qwen3 8B on the same input. Result in `results/SPEED.md`. | 1 run |
| 5 | `clean_base_two_row` | The ablation repeated from the base encoder. | 3 seeds |
| 5 | `qwen_zero`, `qwen_four_row` | Qwen3 8B with the same input, as it is and with four-row training of adapters. **Untested on a GPU**: run `./run.sh smoke_qwen` first. Needs `peft`. | 1 + 3 seeds |

## How to run

```bash
export RELEASED=/path/to/NLI-hebrew-binary-correctness-metric     # the released verifier
export CLEAN=/path/to/verifier_CJ_seed42                          # optional: clean-data checkpoint of experiment 8
export GPU=0 PYTHON=python
./run.sh smoke                 # 20 steps and the full evaluation, to check the machine (minutes)
./run.sh queue                 # priorities 1 to 3, then the table
./run.sh queue all             # everything above
./run.sh aggregate             # table of whatever has finished -> results/RESULTS.md
```

A finished run is skipped when the script is started again, so the queue can be stopped and resumed. Model weights are
deleted after each run (`KEEP_MODEL=1` keeps them). Per run: `outputs/<arm>_<seed or fold>/` with `log.jsonl`, the
scores of the real pairs and of the real sentences, and `console.log`.

Time: a 3,000-step run took about 25 minutes on the Mac GPU; the base-encoder arm has 8,000 steps.

## Data

`train.py` reads five files from `data/` (set `DATA=` for another place). They are not in git.

| File | Content | Built from |
|---|---|---|
| `evq_train.csv`, `evq_validation.csv` | injected sentence pairs with evidence and edited evidence | dataset `9_sentence_pairs` |
| `evq_real_pairs.csv` | the 88 real errors and their corrections (92 sentence pairs) with evidence | dataset `9_sentence_pairs` |
| `real_sent_test.csv` | every sentence of the real erroneous summaries, with evidence and whether a recorded error is in it | `paper/results/eval/real_error_summaries.csv` |
| `real_folds.csv` | the article folds of the real errors | dataset `8_real_error_pairs` |

Either run `./run.sh prepare` on a machine that has those datasets, or copy the five files into `data/`.

## Ablation matrix (all from the released verifier, 3,000 steps, three seeds)

| Arm | Edited evidence (four rows) | Margin | Unrelated-evidence rows |
|---|---|---|---|
| `two_row_ce` | no | no | yes |
| `two_row` | no | yes | yes |
| `no_margin` | yes | no | yes |
| `no_unrelated` | yes | yes | no |
| `four_row` | yes | yes | yes |

`two_row_matched` gives the two-row model the same number of rows as the four-row model, and `four_row_long` (one seed) runs the whole item list once with an evaluation every 1,500 steps, to show whether 3,000 steps is enough.

## One wrong word

Every run scores `data/single_edit_test.csv`: 200 faithful sentences and their copy with one typed word changed (the edits of the paper's table on single edits, where the whole-summary verifier flags 13%). `./run.sh aggregate` prints the result by kind of edit. The start checkpoint with sentence input flags 54% of the edited and 36% of the faithful sentences (AUC 0.61).

## Summary-level score

Every run also scores the sentences of 201 faithful reference summaries (`data/faithful_sent_test.csv`). `./run.sh aggregate` then writes `results/SUMMARY_LEVEL.md`: a summary is scored by its lowest sentence, the threshold is set at 5% and 10% false alarms on the faithful summaries, and the real erroneous summaries are counted at that threshold. The start checkpoint with sentence input gives 21% at 5% false alarms (AUC 0.66).

## Controls logged by every run

Every evaluation now writes three controls into `log.jsonl`, and `./run.sh aggregate` prints them in a second table:

- **Two-sources AUC by kind of edit:** name, number and negation edits (which cannot break agreement in the edited evidence) against Hebrew-specific edits.
- **Evidence alone:** the model scores the evidence and its edited copy with the sentence hidden; 0.5 means it cannot tell them apart.
- **Same evidence for both versions of a real pair:** the erroneous and the corrected sentence are scored against one passage, so a difference cannot come from retrieval.

For the start checkpoint (no four-row training) these are 0.77 and 0.59 by kind of edit, 0.55 for the evidence alone, and 48% against 41% flagged with the same evidence (AUC 0.53).

## Checked before the run (24 Dec)

- No article is shared between training, validation and the real errors; every real-error article is in one fold.
- In a sample of 1,500 four-row items the faithful words are always in the evidence and the injected words in the edited evidence.
- The training file repeats sentence pairs: 9,947 rows hold 2,911 distinct pairs (1,294 with four rows), because a pair recurs in the copies of a summary with more errors. The log therefore also reports the two-sources test on all 123 distinct validation items (`val_quads_distinct`), and the collector uses it.
- The family column lists the families of the whole summary copy. A pair is counted as generic (or Hebrew-specific) only when one of its rows lists generic (or Hebrew-specific) families only: 568 and 435 distinct four-row items. The two groups have the same number of edits per pair and of changed words. The `fam_both` arm draws from more articles (about 410 against 310), which is a difference besides the families.
- Short runs on the Mac: the script, the missing-path check, the ablation (300 steps) and the selection of the three family groups.
- **`clean_base` is not in the queue.** In a 1,500-step run on the Mac (learning rate 2e-5) the base encoder stayed at chance on the two-sources test (0.50). Training uses one item per step, which is too little for an encoder with an untrained output layer. The clean start is therefore `clean_cj`, which begins from the whole-summary verifier trained without the real-error articles and needs `CLEAN=<folder of verifier_CJ_seed42>`. The `clean_base` arm can still be run by hand.
- In the 300-step run of the ablation the AUC on the real pairs already rose from 0.53 to 0.60. The ablation may therefore show that the four-row items are not what helps on real errors.

## Reading the result table

`./run.sh aggregate` prints one row per arm: the two-sources AUC on held-out four-row items; on the real pairs the share
of erroneous and of corrected sentences flagged, their AUC and how often the erroneous sentence is scored below its
correction; the flag rates inside and outside the taxonomy's families; and the sentence test over all real summaries.

- **`two_row` against `four_row`.** If `two_row` reaches the same numbers on the real pairs, the four-row items are not
  what helps on real errors and the paper has to say so. Its two-sources AUC is expected to stay near the start (0.72).
- **Baselines.** Their scores are not calibrated to the 0.5 threshold, so compare them by the AUC columns, by how often the erroneous sentence is below its correction, and by the column that flags 20% of the corrected sentences in every row. First numbers from the Mac (24 Dec): HEntailment two sources 0.61, real pairs AUC 0.51; HebNLI 0.63 and 0.53; the four-row verifier 0.89 to 0.92 and 0.60. FactCG and SummaC-ZS are English models and are not included; LLM judges through an API are not included either.
- **`clean_base`, `clean_cj` against `four_row`.** Similar numbers remove the concern about the 74 articles. The
  base-encoder settings (learning rate 2e-5, 8,000 steps) were chosen without a trial run: read the learning curve in
  `log.jsonl` before trusting a weak result.
- **`fam_*`.** The three arms have the same number of items, so they can be compared with each other; they have fewer
  items than `four_row` and should not be compared with it.
- The split of the real pairs into families is the authors' own reading with no human check, and the sentence test
  uses the recorded errors before screening (the paper uses the 416 screened ones).

Reference values from the Mac (24 Dec): `four_row`, three seeds: two sources 0.89 to 0.92, pairs 47 / 30, AUC 0.60;
`real_pairs`, five folds: 51 / 34, AUC 0.61; before any sentence training: 0.72, 47 / 41, AUC 0.53.

## Night run of 25 Dec: the main model is the clean start

Decision: the paper's main model is `clean_cj` (four-row training from the clean-data checkpoint). The NLI start is one
robustness row. So the main model needs its own controls from the same start; they are new arms:

| Arm | What it gives |
|---|---|
| `clean_two_row` | the two-row control from the clean start (ablation of the main model) |
| `clean_fam_generic`, `clean_fam_hebrew`, `clean_fam_both` | the family comparison from the clean start |

Steps (`RELEASED` and `CLEAN` set as before):

```bash
git pull
cd experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server
./run.sh prepare                      # must list role_swap_test.csv (48 items) and real_four_row_test.csv (15 items)
rm -rf outputs/clean_cj_seed* outputs/four_row_seed* outputs/two_row_seed*      # so they rerun with the role-swap and real four-row tests; the earlier results are saved in results/server_24dec/
./run.sh queue all                    # finished runs are skipped
```

Order inside the queue: four_row and two_row, then `clean_cj`, `clean_two_row` and `clean_fam_*` (three seeds each), then the
remaining ablations, `nli_start*`, `nli_fam_*`, and with `all` the folds, retrieval (now with the oracle row), fluent evidence
and Qwen. `./run.sh aggregate` at the end also writes `results/SCOPE.md`. About 30 new encoder runs of 10 to 20 minutes each.

## Added on 25 Dec, evening: word matching (review of v35)

The review asks whether the two-sources test can be solved by matching words between the sentence and the evidence.
Checked on the Mac with two baselines that only match words (share of sentence words found in the evidence; character
n-gram TF-IDF similarity):

| Test | Word overlap | TF-IDF similarity |
|---|---|---|
| Two sources, 123 injected items: AUC / share of items whose preference reverses with the evidence | 0.59 / 85% | 0.57 / 89% |
| Same-words (role-swap) test, 48 items | 0.56 / 17% | 0.51 / 2% |
| Real pairs: AUC | 0.53 | 0.51 |

So across items word matching is weak (AUC 0.57-0.59 against 0.90), but inside one item it prefers the right evidence as
often as the trained models do (85-89%; four_row 86%). The injected two-sources test alone therefore does not rule word
matching out; the same-words test does, and there the models started from our own verifier reach only 0.68. New arms:

| Arm | What it gives |
|---|---|
| `clean_swap` | four-row training plus 600 template-made same-words items (`../build_same_words_train.py`), from the clean start |
| `clean_swap_a`, `clean_swap_b` | the same with three of the six kinds each, so the other three kinds of the test are unseen in training |
| `clean_fam_generic_two_row`, `clean_fam_hebrew_two_row` | with `clean_fam_generic` and `clean_fam_hebrew`: the 2x2 of injected-error kind by edited-evidence rows |

The same-words training items use other sentence frames than the test and share no name, verb, object or city with it
(the builder stops if they do). `./run.sh prepare` builds them; the arms are in the queue after `clean_fam_*`.

## 25 Dec, after the clean-start results: rerun of the same-words arms

In `results/server_25dec_clean_start/`, every run that trained on the direction items of the same-words data scores
0-12% on the direction kind of the role-swap test (87% without them). Cause: those training sentences only stated the
destination ("travelled to Y"), so the model learnt "the city after 'to'", and the test states the origin. The builder
now writes half of the direction items with the origin. `clean_swap_a` holds no direction items and is unaffected.

```bash
git pull
cd experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server
./run.sh prepare                                   # rebuilds evq_train_swap*.csv
rm -rf outputs/clean_swap_seed* outputs/clean_swap_b_seed*      # results of the first version are in results/server_25dec_clean_start/
for s in 42 13 7; do ./run.sh clean_swap $s; ./run.sh clean_swap_b $s; done
./run.sh aggregate
```

## 26 Dec: word matching, second test, and wider evidence (reviews of v36)

**Misleading-overlap test** (`../build_misleading_overlap_test.py`, built by `prepare`, scored at the end of every run as
`misleading_overlap`): 48 hand-written items in which the evidence says the fact in other words and a distractor holds
the exact word of the unsupported sentence, so word matching favours the wrong sentence. On the Mac the four-row models
from the released verifier are at chance (AUC 0.51-0.52); with the same-words training items 0.80. New arms:

| Arm | Training data |
|---|---|
| `clean_robust` | four-row + the 600 same-words items + misleading-overlap training items (4 kinds; other frames and words than the test, checked by the builder) |
| `clean_robust_a`, `clean_robust_b` | the same with two of the four misleading-overlap kinds each, so two kinds of the test are unseen in training |

**Wider evidence.** GPT-5.4 reaches an AUC of 0.63 on the real pairs with the three evidence sentences and 0.72 with the
whole article. The four-row model of the Mac, trained with three sentences, goes from 0.61 to 0.65 when it is given six.
So train with six: a second data folder built with `K=6` and the same arms.

```bash
git pull
cd experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server
./run.sh prepare                                                   # adds misleading_overlap_test.csv and evq_train_robust*.csv
for s in 42 13 7; do ./run.sh clean_robust $s; ./run.sh clean_robust_a $s; ./run.sh clean_robust_b $s; done
# wider evidence: its own data and output folders
export K=6 MAXLEN=768 DATA=$PWD/data_k6 OUT_ROOT=$PWD/outputs_k6 RESULTS_TAG=_k6
./run.sh prepare
for s in 42 13 7; do ./run.sh clean_cj $s; ./run.sh clean_two_row $s; ./run.sh clean_robust $s; done
./run.sh aggregate; unset K MAXLEN DATA OUT_ROOT RESULTS_TAG
```
To score the new test on runs that are already finished, delete their output folders first (as before).

**Held-out families** (does training on other Hebrew-specific families help on a family never seen?). Arms
`clean_without_gender`, `clean_without_tense`, `clean_without_root`: as `clean_fam_both` (200 + 200 four-row and
250 + 250 two-row items), but no Hebrew-specific training row comes from a summary copy that holds the named families
(`FAMILY_SET=without:<family>+<family>` in `train.py`). Read the held-out kind in the one-word table of `RESULTS.md`
(columns gender, tense, root_pattern) against `clean_fam_generic` (no Hebrew-specific family) and `clean_fam_both` (all).

```bash
for s in 42 13 7; do ./run.sh clean_without_gender $s; ./run.sh clean_without_tense $s; ./run.sh clean_without_root $s; done
./run.sh aggregate
```

Local gate of 26 Dec (Mac, released start, seed 42, `evq_train_robust_a.csv`: misleading-overlap training on gender and
number only): misleading-overlap AUC 0.86 (0.51 without), gender and number 100%, tense (unseen) 66%, negation (unseen)
0%; same-words test 100% of items; two-sources 0.89, real pairs 0.60, one-word 0.82 (unchanged).

**Second real-pair test** (`real_pairs_new.csv`, built by `../extend_real_pairs.py`; `prepare` writes `real_new_test.csv`
and every run scores it as `real_new`): 87 further real errors with a minimal correction, 42 of them from the newer
LLMs. Of 200 screened errors without a correction (newer LLMs first), the writer declined 50 (44 "not an error", 6 "no
minimal fix"), 2 changed too many words, the first judge rejected 25 and the second 14, and 22 calls failed; all
decisions are in `real_pairs_new_candidates.csv`. On the Mac the four-row models from the released verifier reach an
AUC of 0.60 on them (newer LLMs 0.63), as on the first real pairs (0.61). 114 screened errors were not processed yet.
