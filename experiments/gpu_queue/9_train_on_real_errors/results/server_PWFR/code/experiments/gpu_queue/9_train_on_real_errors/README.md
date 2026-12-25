# 9. Training on real LLM errors with their corrections, cross-validated by article

## Goal

Find out whether the verifier detects real LLM errors once real errors are in its training data. Experiments 1 to 8
train on injected errors only; this is the only experiment that trains on the kind of error the paper measures.

## Gap it closes

- The paper's central result is negative: the verifier flags 7.5% of the 333 real erroneous summaries, and its score
  does not move when a real error is corrected. No experiment so far could turn that into a detector.
- A reviewer's question after any negative transfer result: "is the encoder unable to see these errors, or was it
  only never shown them?" This experiment answers it either way.

## Data

`thesisdatasets/finetune_datasets/8_real_error_pairs/` (build: `build_real_error_pairs.py`, from repository files):

- `real_pairs.csv`: 88 pairs. Each is a real LLM summary with a verified error (`hypothesis`) and the same summary
  with that one sentence replaced by its minimal correction (`original_hypothesis`); median 2 changed words in a
  272-word summary. 74 summaries, 70 articles, five older LLMs (DictaLM 2.0 28, Qwen3-14B 26, gpt-oss-20B 14,
  Gemma-3-12B 13, GPT-3.5-Turbo 7). Corrections were written and verified by LLMs (6 rejected items are dropped).
- 22 pairs come from summaries with no other recorded error; there the corrected summary is labelled faithful. In the
  other 66 the summary has one or two more recorded errors, so the corrected summary gets the margin term only and
  never the label "faithful".
- `real_folds.csv`: five folds by article over all 207 article ids of the 333 real erroneous summaries. Pairs per fold
  15 / 17 / 20 / 18 / 18; real erroneous summaries per fold 61 / 67 / 74 / 69 / 62.
- Injected pairs, Natural rows, dense negatives and faithful rows for replay: `6_verifier_retrain_balanced_errors/train_B2.csv`,
  which contains no article of the real erroneous summaries.

## Models

All start from the released verifier, learning rate 1e-5, two epochs, pairwise margin with faithful replay (the
recipe of arm `PWF` of experiment 4), seed 42.

| Arm | Training pairs | Models |
|---|---|---|
| `RPI` | 600 injected pairs + the real pairs of four folds, each 4 times (about 280) | one per fold: 5 |
| `RP` | the real pairs of four folds only, each 8 times (about 560) | one per fold: 5 |
| `INJ` | 600 injected pairs, no real pair (the control) | 1, used for all folds |

`RPI` against `INJ` isolates the real pairs: same recipe, same injected pairs, same number of epochs.

## Design

- Cross-validation by article: the model of fold k never sees a pair or a summary of the articles of fold k, and
  only that model scores them. So all 88 pairs and all 333 real erroneous summaries get an out-of-fold score.
- No gate and no checkpoint selection: the model after the last step is evaluated. Nothing about the test fold, and
  no injected validation pair, decides which model is kept.
- Evaluation (`evaluate_real_cv.py`, tables in `./results/real_cv_summary.md`), each with an interval from a
  bootstrap over articles:
  - share of pairs where the erroneous summary scores below its correction by more than 0.05, and the paired
    difference from the released verifier on the same pairs;
  - the same with no article: if a trained model orders the pairs without the article, it learned what a correction
    looks like and not to check the source;
  - a summary-only n-gram classifier trained on the other folds, as a second control for that;
  - corrected summaries flagged, on the 22 pairs with no other recorded error (false alarms on real LLM text);
  - the 333 real erroneous summaries flagged at threshold 0.5 and at 1, 5 and 10% false alarms on the benchmark's
    639 faithful Injected summaries, also without the 70 articles of the pairs;
  - per model: benchmark AUC on a fixed sample and false alarms on faithful Injected.

## Requirements

- One GPU with 24 GB or more per run; the 11 runs are independent.
- The Python environment of the earlier server runs (torch, transformers, pandas, scikit-learn, scipy).
- The repository at the current commit of branch `updatev1`.
- `thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/` copied to the server (not in git).
- `thesisdatasets/finetune_datasets/8_real_error_pairs/`: copy it, or build it on the server with
  `python thesisdatasets/finetune_datasets/8_real_error_pairs/build_real_error_pairs.py` (needs
  `paper/results/eval/real_error_summaries.csv`; `paper/results/eval/build_real_error_summaries.py` builds that).
- The released verifier at `~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric`.
- Before the first run: `python ../validate_data.py` must end with `total FAIL lines: 0`.

## Command

```bash
export RELEASED=~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric
GPU=0 ./run.sh INJ all
for k in 0 1 2 3 4; do GPU=$k ./run.sh RPI $k & done; wait
for k in 0 1 2 3 4; do GPU=$k ./run.sh RP $k & done; wait
./run.sh evaluate                    # ./results/real_cv_summary.md
```

About 1 hour per run (1,200 to 1,800 steps; an estimate, not measured on the server) and about 30 minutes of
evaluation in total. The whole experiment is about 12 GPU-hours.

## Expected results

Not known; this has not been run. The honest range:

- Reference points on the same 88 pairs: the released verifier's score hardly moves between error and correction;
  the strongest LLM judges get at most 40% of the pairs fully right.
- The training set is very small: about 70 pairs per fold, from five older models. A clear gain on the 88 pairs is
  possible, since the test pairs are of the same kind as the training pairs. A gain on the 333 summaries at a matched
  false-alarm rate is less likely: 68 of them are from ten newer models that have no pair in training, and their
  summaries are several times longer.
- The result of one fold on the Mac (arm `RPI`, fold 3) is added to `../VALIDATION.md` when it ends.

## Two rules for reading the results

1. **Real errors are judged at a matched false-alarm rate**, not only at threshold 0.5. The pilot of experiment 4
   went from 7.5% to 19.5% at threshold 0.5 and from 18.0% to 18.3% at 5% false alarms.
2. **A gain counts only if it is not there without the article.** Corrections were written by an LLM; a model can
   learn to recognise a corrected sentence. Read the no-article row and the n-gram control before the main row.

## How to read the outcome

- `RPI` or `RP` clearly above `INJ` and the released verifier on the pairs (interval of the paired difference above
  zero), not reproduced without the article, and more of the 333 flagged at 5% false alarms: the encoder can detect
  these errors once it is shown them. The paper's ending changes from "does not transfer" to "the limit is the
  training data, not the model", with 88 pairs as a first demonstration.
- A gain on the pairs but not on the 333 summaries: the model learned the paired task on five older models and does
  not generalise to whole summaries of other models. Report both.
- A gain that is also there without the article, or matched by the n-gram control: the model learned the look of a
  correction. Not a detection result.
- No gain: with this much real data the encoder does not learn the errors. The negative result holds more strongly;
  the next step would be more real pairs (81 further candidates are stored without a verified correction).

## Limits to state in the paper

- 88 pairs, 70 articles, five older models; corrections written and verified by LLMs, not by a human.
- Every pair was first found by an LLM judge, so the set holds the errors that judges can see.
- 66 of the 88 corrected summaries still contain another recorded error.
- No verified faithful LLM summaries exist beyond the 22 corrected ones, so false alarms on real LLM text rest on 22 items.
