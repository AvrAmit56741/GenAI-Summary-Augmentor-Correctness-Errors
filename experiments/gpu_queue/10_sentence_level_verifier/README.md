# 10. Sentence-level verifier: train on the changed sentence, score sentence by sentence

## Goal

Find out whether real errors become detectable when the verifier judges one summary sentence at a time. A real error
changes one or two words in one sentence of a summary of about 290 words (median 14 sentences); every experiment so
far scores the whole summary in one pass.

## Gap it closes

- "Nothing in the paper detects the real errors." Experiment 9 adds real errors to training but keeps the unit (whole
  summary). This experiment changes the unit.
- The released verifier already shows the problem: on the 88 real pairs it scores the erroneous summary below its
  correction by more than 0.05 in almost no pair, because one changed sentence barely moves a whole-summary score.

## Data

`thesisdatasets/finetune_datasets/9_sentence_pairs/` (build: `build_sentence_pairs.py`, from datasets 6 and 8):

| File | Content |
|---|---|
| `sent_train.csv` | 9,947 injected sentence pairs (article, faithful sentence, the same sentence with the error), cut from the 4,000 summary pairs of `train_B2.csv`; median 16 words |
| `sent_validation.csv` | 1,000 injected sentence pairs of the validation articles, plus that file's faithful and Natural rows |
| `sent_real_pairs.csv` | 92 real sentence pairs from the 88 real pairs (three pairs differ in more than one sentence), with the folds of dataset 8 |

Natural rows, dense negatives and extra faithful rows stay whole summaries (from `train_B2.csv`), so the model keeps
its whole-summary reading. The wrong-article rows are single sentences.

## Models

All start from the released verifier, learning rate 1e-5, two epochs, pairwise margin with faithful replay, seed 42.

| Arm | Training pairs | Models |
|---|---|---|
| released, no training | none: the released verifier scored sentence by sentence | 0 |
| `SINJ` | 600 injected sentence pairs (the control without real errors) | 1, used for all folds |
| `SRPI` | 600 injected sentence pairs + the real sentence pairs of four folds, each 4 times | one per fold: 5 |
| `SRP` | the real sentence pairs of four folds only, each 8 times | one per fold: 5 |

## Run

```bash
python thesisdatasets/finetune_datasets/9_sentence_pairs/build_sentence_pairs.py
export RELEASED=/path/to/NLI-hebrew-binary-correctness-metric
GPU=0 ./run.sh SINJ all
for f in 0 1 2 3 4; do GPU=0 ./run.sh SRPI $f; GPU=0 ./run.sh SRP $f; done
./run.sh evaluate
```

Eleven runs of about one hour. The evaluation runs twice (lowest sentence score; whole summary) and the
sentence-by-sentence pass makes about ten times more forward passes: allow two to four GPU-hours per arm.

## Reading the result

Tables: `results/real_cv_summary_sentmin.md` (sentence by sentence) and `results/real_cv_summary.md` (whole summary).

| Measure | Success |
|---|---|
| Changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05 | `SRPI` clearly above the released verifier and above `SINJ`, interval over articles excludes 0 |
| Real erroneous summaries flagged at 5% false alarms, sentence by sentence | above the released verifier's whole-summary value (about 18 to 24%) |
| Correction flagged at the 5% threshold, summaries with no other recorded error (22) | stays low; a high value means the model flags LLM-written text, not errors |
| The same pairs with no article | stays near the released value; a rise means a surface shortcut |
| Benchmark sanity and held-out injected pairs | not below the released verifier |

## Known risks, stated before the run

- **Lowest-sentence scoring favours long summaries.** Real summaries have a median of 14 scored sentences, faithful
  Injected references 9. More sentences give more chances for one low score, so the matched false-alarm threshold
  (set on the references) flatters the detection rate. The paired measures and the 22 clean corrected summaries are
  the controls; read them first.
- A sentence alone can lack its referent (a pronoun, a dropped subject). No context sentence is added.
- Rehearsal on the Mac at tiny size: the released verifier scored sentence by sentence flagged 9 of 10 real summaries
  and 1 of 3 faithful references at threshold 0.5. Tiny numbers, but they point at the first risk above.
- The sentence splitter is a rule (punctuation and line breaks). Sentences under four words are not scored.
- With 88 pairs the interval is wide; chance of a clear result on the sentence measure: good; on whole summaries: unknown.
- The paper dropped a claim-level detector on the advisor's request. This is a sentence-level variant of the same
  verifier, not a claim extractor; check with the advisor before it enters the text.
