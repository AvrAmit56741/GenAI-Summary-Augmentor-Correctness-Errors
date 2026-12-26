# Experiment 13, runs of 26 Dec: what to run, what to expect, how to read it

Four questions from the reviews of v36 and v37, each with its runs. All start from the clean checkpoint (`CLEAN`), three
seeds, 3,000 steps, the same settings as `clean_cj`.

| # | Question | Runs | New test or data |
|---|---|---|---|
| 1 | Does more evidence raise the AUC on real errors? | `clean_cj`, `clean_two_row`, `clean_robust` with six evidence sentences (`K=6`) | none (same tests, built with six sentences) |
| 2 | Is the two-sources result word matching? | `clean_robust`, `clean_robust_a`, `clean_robust_b` | `misleading_overlap_test.csv` (48 items) |
| 3 | Does the result hold on other real errors and on the newer LLMs? | every run scores it | `real_pairs_new.csv` (87 pairs, 42 from the newer LLMs) |
| 4 | Does training on other Hebrew-specific families help on a family never seen? | `clean_without_gender`, `clean_without_tense`, `clean_without_root` | none (one-word test, by kind) |

## Data

- **Six evidence sentences.** `K=6` makes every builder retrieve six article sentences per summary sentence instead of
  three (training, validation, both real-pair tests, real sentences, one-word test). The same-words and
  misleading-overlap tests hold no article text and are identical for both sizes. `MAXLEN=768` keeps the longer
  evidence from being cut. It has its own data folder, output folder and result files (`RESULTS_k6.md`).
- **Misleading-overlap test.** Hand-written templates, four kinds (gender, tense, number, negation), 12 items each. The
  evidence states the fact in other words and a second fact about someone else holds the exact word of the unsupported
  sentence, so word overlap favours the wrong sentence on 60 of the 96 evidence sides and ties on the rest.
- **Misleading-overlap training items** (`evq_train_robust*.csv`): 324 template items of the same four kinds with other
  frames, names and content words than the test (the builder stops if a content word is shared). `_a` holds gender and
  number only, `_b` tense and negation only, so each leaves two kinds of the test unseen.
- **Second real-pair test.** 200 screened errors without a correction were processed, the newer LLMs first
  (`extend_real_pairs.py`): one LLM wrote a minimal correction; two LLM judges of different families saw the article and
  the two sentences in random order and had to say, with an exact quote, that the correction is supported and the
  original is not. 87 pairs were kept (median 2 changed words); every decision is in `real_pairs_new_candidates.csv`.
  No pair is one of the first 88 and no article is a training article.

## How to run

```bash
git pull
cd experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server
export CLEAN=<folder of verifier_CJ_seed42>          # as in the earlier clean-start runs

# 1. data and checks (three evidence sentences)
./run.sh prepare                                     # ends with "24 of 24 checks passed"; do not train if a check fails

# 2. six evidence sentences: the runs aimed at the real-error AUC. Run these first.
export K=6 MAXLEN=768 DATA=$PWD/data_k6 OUT_ROOT=$PWD/outputs_k6 RESULTS_TAG=_k6
./run.sh prepare                                     # the same 24 checks on the six-sentence data
for s in 42 13 7; do ./run.sh clean_cj $s; ./run.sh clean_two_row $s; ./run.sh clean_robust $s; done
./run.sh aggregate                                   # -> results/RESULTS_k6.md
unset K MAXLEN DATA OUT_ROOT RESULTS_TAG

# 3. word matching and held-out families (three evidence sentences)
for s in 42 13 7; do ./run.sh clean_robust $s; ./run.sh clean_robust_a $s; ./run.sh clean_robust_b $s; done
for s in 42 13 7; do ./run.sh clean_without_gender $s; ./run.sh clean_without_tense $s; ./run.sh clean_without_root $s; done

# 4. the two new tests on the main model and its two-row control (their old outputs lack them)
rm -rf outputs/clean_cj_seed* outputs/clean_two_row_seed*
for s in 42 13 7; do ./run.sh clean_cj $s; ./run.sh clean_two_row $s; done
./run.sh aggregate                                   # -> results/RESULTS.md
```

36 runs: 9 with six sentences, 9 word matching, 9 held-out families, 6 reruns, and the 3 `clean_swap` reruns if they
are not finished. Send back `results/RESULTS.md`, `results/RESULTS_k6.md` and the `outputs*/<run>/log.jsonl` and
`*_step3000.csv` files, as before.

## Checks on the server

- `./run.sh prepare` and `./run.sh validate` run `validate_data.py`: 24 checks, among them article disjointness of
  training, validation and both real-pair tests; that the second real pairs are screened findings, are not among the
  first 88 and change one to five words; that word overlap never favours the supported sentence of the
  misleading-overlap test; that no template training item equals a test text; that enough items remain for each
  held-out family. A failed check exits with an error.
- In `console.log` of a held-out run, the line `family set without:... four-row items 400 two-row items 500`.
- In `console.log` of a six-sentence run, nothing about truncation; the data check prints evidence of about 750
  characters against about 350.
- A finished run has `done`, and `log.jsonl` whose last line holds `real_new` and `misleading_overlap`.

## Expected results, from the Mac (released start, so the level may differ by about 0.02)

| Run | Measure | Before | Expected |
|---|---|---|---|
| Six sentences, `clean_cj` | real pairs AUC (92) | 0.63 | 0.65 to 0.67 (models trained with three sentences and scored with six: 0.60 to 0.65 on all three seeds) |
| Six sentences, `clean_cj` | two-sources AUC | 0.90 | 0.88 to 0.91 |
| `clean_robust` | misleading-overlap AUC | 0.51 | 0.85 or more (gate with two kinds: 0.86) |
| `clean_robust` | same-words test, items right | 57% | 90% or more (gate: 100%) |
| `clean_robust` | two-sources / real pairs / one-word | 0.90 / 0.63 / 0.83 | unchanged within 0.02 |
| `clean_robust_a`, `_b` | unseen kinds of the misleading-overlap test | 0% | tense partly (gate: 66%), negation near 0% (gate: 0%) |
| any four-row run | second real pairs AUC (87) | n/a | 0.60 to 0.63, newer LLMs not below older (Mac: 0.60, newer 0.63) |
| `clean_without_*` | one-word test, held-out kind, share flagged | generic only: gender 13%, tense 6% | unknown; this is the question |

## How to read it

1. **Six sentences.** If the real-pair AUC of `clean_cj` rises by 0.02 or more on all three seeds and the two-sources
   AUC does not fall by more than 0.02, six sentences becomes the setting of the main model and the paper reports the
   three-sentence row as the control. If it does not rise, the real-error limit is not the evidence size and the paper
   keeps three.
2. **Word matching.** If `clean_robust` passes the misleading-overlap and same-words tests with the other tests
   unchanged, it becomes the main model and the paper gains a three-row table (word overlap, four-row, four-row with
   the control items). The `_a` and `_b` runs say how much carries over to kinds not trained on; report them as they
   come out.
3. **Second real pairs.** An AUC within about 0.03 of the first real pairs, on the newer LLMs too, means the result
   does not depend on the first 88 pairs or on the five older LLMs.
4. **Held-out families.** Compare the held-out kind between `clean_fam_generic` (never saw a Hebrew-specific family),
   `clean_without_<family>` and `clean_fam_both`. Clearly above generic: the Hebrew-specific training carries over to an
   unseen family. At the generic level: each family has to be injected to be learned, which supports the wide
   family set of the pipeline.

## Added later on 26 Dec: the selected real pairs

The first 88 real pairs were the pairs that existed (older LLMs only, unchecked family labels, typos and weak
differences among them); they were never chosen as a test. `real_pairs_selected.csv` lists 81 errors chosen from all
175 real pairs by reading each one without model scores: a clear factual error of an injected family, at most two per
article, the newer LLMs preferred (28 of 81; 14 LLMs; 17 families). It is also the item set of the human annotation.
`./run.sh aggregate` prints a table "Selected real pairs" from the per-pair score files, so no run is repeated for it;
a run needs both `real_scores_step*.csv` and `real_new_step*.csv`, which every run started after this pull writes.

On the 36 selected pairs that are among the first 92 (server scores of 25 Dec; the rest needs the new runs):

| Model | All 92 | Selected 36 | Removed 56 |
|---|---|---|---|
| MorphEvalHeb-Sent, clean start | 0.63 | 0.67 | 0.61 |
| two-row control | 0.62 | 0.62 | 0.61 |
| generic errors only / both kinds | 0.56 / 0.63 | 0.60 / 0.68 | 0.53 / 0.59 |
| HebNLI, untrained | 0.53 | 0.54 | 0.52 |
| Qwen3 8B / GPT-5.4-mini / GPT-5.4 (same input) | 0.62 / 0.63 / 0.63 | 0.65 / 0.69 / 0.69 | 0.59 / 0.59 / 0.59 |
| GPT-5.4, whole article | 0.72 | 0.80 | 0.65 |

Differences on the selected 36 (bootstrap over pairs): main minus untrained HebNLI +0.13 [0.03, 0.23]; four-row minus
two-row +0.06 [0.00, 0.11]; both kinds minus generic only +0.07 [0.01, 0.15]; main minus GPT-5.4 -0.01 [-0.10, 0.07].
Report both sets in the paper, with the selection rule.

## Block 5: every row of the paper's tables on the new real-error sets

The runs of 24 and 25 Dec scored only the first 92 pairs, and their weights were not kept, so each row of the paper's
tables needs its run again to get the second real pairs and the selected 81. Same commands as before; delete the old
output folder of a run first. `KEEP_MODEL=1` keeps the weights of the main model (about 1.4 GB a run), so a later test
set is scored with `EVAL_ONLY=1` in minutes instead of a new training.

```bash
cd experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server
export CLEAN=<folder of verifier_CJ_seed42>
# main model, with the weights kept (replaces step 4 above for clean_cj)
rm -rf outputs/clean_cj_seed*;      for s in 42 13 7; do KEEP_MODEL=1 ./run.sh clean_cj $s; done
# its controls and the family table (clean start)
rm -rf outputs/clean_two_row_seed* outputs/clean_fam_*_seed*
for s in 42 13 7; do ./run.sh clean_two_row $s; for a in clean_fam_generic clean_fam_hebrew clean_fam_both clean_fam_generic_two_row clean_fam_hebrew_two_row; do ./run.sh $a $s; done; done
# the other start checkpoints of the ablation table
rm -rf outputs/four_row_seed* outputs/two_row_seed* outputs/nli_start_seed* outputs/nli_start_two_row_seed*
for s in 42 13 7; do ./run.sh four_row $s; ./run.sh two_row $s; ./run.sh nli_start $s; ./run.sh nli_start_two_row $s; done
# models that are only scored, no training: the NLI baselines and Qwen3 8B
rm -rf outputs/base_* outputs/qwen_zero;  ./run.sh baselines;  ./run.sh qwen_zero
# more evidence for the main model: ten sentences (the six-sentence block is above)
export K=10 MAXLEN=1280 DATA=$PWD/data_k10 OUT_ROOT=$PWD/outputs_k10 RESULTS_TAG=_k10
./run.sh prepare;  for s in 42 13 7; do ./run.sh clean_cj $s; done;  ./run.sh aggregate;  unset K MAXLEN DATA OUT_ROOT RESULTS_TAG
./run.sh aggregate
```

33 training runs and 4 scoring-only runs. Order if time is short: the main model with kept weights, the six- and
ten-sentence blocks, `clean_two_row`, the baselines and Qwen, then the family table, then the other start checkpoints.

Reference from OpenRouter (26 Dec), same three-sentence input, selected 81: GPT-5.4-mini 0.67, GPT-5.4 0.71 (newer
LLMs 0.75, older 0.69); GPT-5.4 with the whole article 0.81. The local four-row model from the released start: 0.64.

## Block 6: whole-article evidence

Why: GPT-5.4 goes from 0.71 to 0.81 on the selected 81 when it reads the whole article instead of three sentences, so
the missing signal is in the article outside the retrieved sentences. Six sentences gave the encoder +0.04 on all 175
errors and ten gave nothing, and scoring a three-sentence model on whole articles without retraining gave 0.59, so the
model has to be trained on the input it is scored on. The encoder accepts 4,096 tokens; articles have a median of
1,300 tokens and none is above 3,400.

Two evidence forms, set by `EVIDENCE` at `prepare` time (every training row and every test file is built with it; the
hand-written word tests keep their own evidence):

| `EVIDENCE` | Evidence given with the sentence |
|---|---|
| `focus_article` | the three retrieved sentences, then ` || `, then the whole article (run this first) |
| `article` | the whole article only, no retrieval |

The counterfactual evidence of the four-row items is the same text with the faithful words replaced everywhere, so the
edit also changes the article part. `AMP=1` halves the memory (bfloat16); `EVAL_BS=4` keeps scoring within 24 GB.

```bash
cd experiments/gpu_queue/13_source_dependent_sentence_verifier/gpu_server
export CLEAN=<folder of verifier_CJ_seed42>
for m in focus_article article; do
  export EVIDENCE=$m MAXLEN=4096 AMP=1 EVAL_BS=4 DATA=$PWD/data_$m OUT_ROOT=$PWD/outputs_$m RESULTS_TAG=_$m
  ./run.sh prepare                      # must end with "25 of 25 checks passed"
  for s in 42 13 7; do KEEP_MODEL=1 ./run.sh clean_cj $s; ./run.sh clean_two_row $s; ./run.sh clean_robust $s; done
  ./run.sh aggregate
done
unset EVIDENCE MAXLEN AMP EVAL_BS DATA OUT_ROOT RESULTS_TAG
```

18 runs. If time is short: `focus_article` with `clean_cj` on three seeds, then `clean_robust`, then the rest.
If a run stops with out-of-memory, set `MAXLEN=3072` (11 rows in 300 are longer and lose their tail).

Server checks: `prepare` prints "median evidence words" near 1,000; `console.log` of a run shows the loss falling in
the first 500 steps; step time is several times that of the three-sentence runs.

How to read it (table "Selected real pairs" in `results/RESULTS_<mode>.md`, against `results/RESULTS.md`):

| Outcome on the selected 81 (three sentences: 0.64) | Reading |
|---|---|
| 0.70 or more on all three seeds, two-sources AUC kept at 0.88 or more | the evidence was the limit; whole-article evidence becomes the main model |
| 0.66 to 0.69 | a gain of the size of six sentences; report as an evidence-size row |
| 0.64 or less, or two-sources AUC below 0.85 | the encoder does not use the wider context; keep six sentences |

Also read: two-sources AUC and the Hebrew-specific column (source dependence must not drop), the misleading-overlap
and role-swap tables for `clean_robust`, and the false alarms on the corrected sentences.

Local gate (Mac, released start, `focus_article`, input cut to 1,024 tokens for memory, 400 steps): loss 2.32 at step
200 and 1.80 at step 400; two-sources AUC 0.66 before training, 0.76 at step 200, 0.79 at step 400 (Hebrew-specific
edits 0.61, 0.69, 0.71). The model learns on this input. The full-length run does not fit the Mac (out of memory at
2,048 tokens), so the comparison with six sentences is the server's.
