# 12. A Hebrew LLM fine-tuned as the verifier

## Goal

Find out whether a generative Hebrew LLM, trained with the same pairs and the same loss as the encoder, detects the
real errors that the encoder misses.

## Gap it closes

- LLM judges flag 57% of the verified real errors; the encoder verifier flags 7.5% of the erroneous summaries. All of
  experiments 1 to 10 keep the encoder. This experiment changes the model.
- It also gives the paper an open, local judge for the real errors, which the API judges (blocked by the key limit)
  cannot give.

## Model and method

- Base: `dicta-il/DictaLM-3.0-1.7B-Instruct` (set `LLM_BASE` for another model).
- Input: one chat turn with the article and the summary and the question "is everything in the summary supported by
  the article? answer yes or no" (Hebrew). Score = P(yes) / (P(yes) + P(no)) for the first answer token.
- Training: low-rank adapters (rank 16, all attention and feed-forward projections), learning rate 1e-4, two epochs,
  the pairwise script of experiment 4 with `PW_BACKEND=llm`: cross-entropy on both sides, margin between a summary
  and its erroneous copy, wrong-article rows, Natural rows, dense negatives, faithful replay.
- Article limit 6,144 tokens of this tokenizer (2 of the 209 articles of the real summaries are longer; median 2,369).

| Arm | Training | Models |
|---|---|---|
| `LZS` | none: the LLM as it is | 0 (a folder that names the base model) |
| `LINJ` | 600 injected pairs (dataset 6) | 1, used for all folds; gate at step 300 |
| `LRPI` | 600 injected pairs + the real pairs of four folds (dataset 8), each 4 times | one per fold: 5 |

## Run

```bash
pip install peft            # with transformers 4.x; see "Library versions"
GPU=0 ./run.sh LZS all
GPU=0 ./run.sh LINJ all
for f in 0 1 2 3 4; do GPU=0 ./run.sh LRPI $f; done
./run.sh evaluate           # table: results/real_cv_summary.md, with the released encoder beside the LLM arms
```

Six training runs. Time is not measured on the server; estimate one and a half to three hours each on one GPU with
24 GB or more (bfloat16, one sequence at a time).

## Library versions

Tested together on the Mac: `transformers 4.53.3` with `peft 0.22.0` (training, saving, loading, evaluation with the
released encoder in the same table). With `transformers 5.27` the NeoDictaBERT models returned NaN scores; the
evaluation stops with a message if that happens. Use one environment with transformers 4.x for everything.

## Reading the result

Same table as experiment 9. Success: `LRPI` scores the erroneous summary below its correction in clearly more pairs
than the released encoder and than `LINJ`, flags more real erroneous summaries at 5% false alarms, and keeps the 22
clean corrected summaries unflagged. `LZS` shows what the LLM does with no training; `LINJ` shows what injected
training adds; `LRPI` minus `LINJ` is the effect of real errors.

## Known risks, stated before the run

- Rehearsed at tiny size only (16 and 12 steps, article limit 512 tokens): training, saving, loading and evaluation
  run end to end; nothing is known about what the model learns.
- A 1.7B model may be too small; the API judges are far larger. A larger base (`LLM_BASE`) needs more memory and is
  not rehearsed.
- The gate of `LINJ` uses the same rule as experiment 4 (training pairs must improve by step 300); the threshold was
  set for the encoder.
- The no-article control matters more here: an LLM may know facts about the news items from pretraining.
