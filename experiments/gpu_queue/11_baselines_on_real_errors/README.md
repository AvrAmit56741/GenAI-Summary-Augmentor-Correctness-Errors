# 11. Scoring items on the real errors: baselines, open LLM judges, a summary-only encoder

No new method. Three comparisons that reviewers asked for, all reported in the table of experiment 9 (88 real pairs,
333 real erroneous summaries, matched false-alarm rates, benchmark sanity).

| Command | What it scores | Gap it closes | Cost |
|---|---|---|---|
| `./run.sh baselines` | HEntailment and HebNLI as they are, whole summary and sentence by sentence | "7.5% has no baseline beside it" | about 2 GPU-hours |
| `./run.sh judges` | Open LLMs asked yes or no, no training. `LLM_JUDGES="hub_id hub_id"` | A second, local judge on the real errors without the API | about 1 GPU-hour per LLM |
| `./run.sh summary-only` then `./run.sh summary-only-evaluate` | NeoDictaBERT trained with the released recipe on dataset 7 with every article replaced by "-" | "Add a summary-only encoder baseline" | training 1 to 2 hours (short inputs) |

Not covered here: SummaC-ZS, FactCG, ENFS and BERTScore on the real errors exist for the 265 older summaries only
(`paper/results/eval/exp_real_errors_models.py`), without matched false-alarm rates.

## Reading the result

- Baselines: if a general Hebrew NLI model orders the real pairs as well as the verifier, the verifier's training
  added nothing for real errors; if all are near chance, the limit is shared.
- Judges: the yes/no score of an untrained LLM at a matched false-alarm rate, beside the encoder.
- Summary-only encoder: its benchmark AUC shows how much of the benchmark can be solved without the article; its
  rate on real errors shows how much of the "detection" is style.

## Status

- All three commands rehearsed at tiny size on the Mac.
- The summary-only encoder is trained and scored (24 Dec, seed 42): `results/summary_only/`. AUC 0.996 on Injected and 0.963 on Natural without the article; no detector on real errors.
