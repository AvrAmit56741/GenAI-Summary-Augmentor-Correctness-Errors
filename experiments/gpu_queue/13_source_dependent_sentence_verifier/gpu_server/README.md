# Experiment 13 on a GPU: the runs the reviews ask for

One script, `run.sh`, runs every arm of the source-dependent sentence verifier (`../train.py`) and collects the results.
Written on 24 Dec 2026. Tested on the Mac with a 20-step run (`./run.sh smoke`) and with the collector on the runs that
already exist; not yet run on the server.

## What each arm answers

| Priority | Arm (`./run.sh <arm> <seed or fold>`) | Question from the reviews | Runs |
|---|---|---|---|
| 1 | `four_row`, `two_row` | Is the gain caused by the four-row counterfactual items, or only by reading one sentence with short evidence? `two_row` is the same run without the rows that use the edited evidence. | 3 seeds each |
| 2 | `two_row_matched` | The same ablation with 4,760 steps, so that it trains on as many rows as `four_row` (a four-row item gives four rows, the ablation two). | 3 seeds |
| 2 | `clean_base` | The main runs start from the released verifier, whose training data held 74 articles of the real erroneous summaries. Same training from the base encoder, which saw none. | 3 seeds |
| 2 | `clean_cj` | The same from the clean-data whole-summary checkpoint of experiment 8 (`CJ_seed42`), with the main settings. Needs `CLEAN=<path>`. | 3 seeds |
| 3 | `fam_generic`, `fam_hebrew`, `fam_both` | Does the Hebrew-specific part of the injected data matter? Training items whose edits are all from the 9 cross-lingual families, all from the Hebrew-specific ones, or half of each; 400 four-row and 500 two-row distinct items in every arm. | 3 seeds each |
| 4 | `real_pairs`, `real_sent`, `real_both` | Real errors of other articles added to training (pairs, single sentences, both), five folds; each real item is scored by the model that did not train on its article. | 5 folds each |
| 4 | `clean_cj_real_pairs` | The headline real-pairs result from the clean start. | 5 folds |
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

## Checked before the run (24 Dec)

- No article is shared between training, validation and the real errors; every real-error article is in one fold.
- In a sample of 1,500 four-row items the faithful words are always in the evidence and the injected words in the edited evidence.
- The training file repeats sentence pairs: 9,947 rows hold 2,911 distinct pairs (1,294 with four rows), because a pair recurs in the copies of a summary with more errors. The log therefore also reports the two-sources test on all 123 distinct validation items (`val_quads_distinct`), and the collector uses it.
- The family column lists the families of the whole summary copy. A pair is counted as generic (or Hebrew-specific) only when one of its rows lists generic (or Hebrew-specific) families only: 568 and 435 distinct four-row items. The two groups have the same number of edits per pair and of changed words. The `fam_both` arm draws from more articles (about 410 against 310), which is a difference besides the families.
- Short runs on the Mac: the script, the missing-path check, the ablation (300 steps) and the selection of the three family groups.
- In the 300-step run of the ablation the AUC on the real pairs already rose from 0.53 to 0.60. The ablation may therefore show that the four-row items are not what helps on real errors.

## Reading the result table

`./run.sh aggregate` prints one row per arm: the two-sources AUC on held-out four-row items; on the real pairs the share
of erroneous and of corrected sentences flagged, their AUC and how often the erroneous sentence is scored below its
correction; the flag rates inside and outside the taxonomy's families; and the sentence test over all real summaries.

- **`two_row` against `four_row`.** If `two_row` reaches the same numbers on the real pairs, the four-row items are not
  what helps on real errors and the paper has to say so. Its two-sources AUC is expected to stay near the start (0.72).
- **`clean_base`, `clean_cj` against `four_row`.** Similar numbers remove the concern about the 74 articles. The
  base-encoder settings (learning rate 2e-5, 8,000 steps) were chosen without a trial run: read the learning curve in
  `log.jsonl` before trusting a weak result.
- **`fam_*`.** The three arms have the same number of items, so they can be compared with each other; they have fewer
  items than `four_row` and should not be compared with it.
- The split of the real pairs into families is the authors' own reading with no human check, and the sentence test
  uses the recorded errors before screening (the paper uses the 416 screened ones).

Reference values from the Mac (24 Dec): `four_row`, three seeds: two sources 0.89 to 0.92, pairs 47 / 30, AUC 0.60;
`real_pairs`, five folds: 51 / 34, AUC 0.61; before any sentence training: 0.72, 47 / 41, AUC 0.53.
