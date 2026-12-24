# Experiment 11 results: baselines on the real errors (server run, 24 Dec 2026)

`./run.sh baselines` on an RTX 2080 Ti (237 min): the released verifier, HEntailment and HebNLI, used as they are
(no training on these data), on the 88 real pairs and the 333 real erroneous summaries, with the matched
false-alarm thresholds of experiment 9. Two scorings: the whole summary at once (`real_cv_summary.md`) and each
sentence against the article, the summary taking its lowest sentence score (`real_cv_summary_sentmin.md`).
Evaluation set of 2700 items (newer code than the experiment 9 server run).

## Main numbers

| Measure | released, whole | released, per sentence | HEntailment whole / per sentence | HebNLI whole / per sentence |
|---|---|---|---|---|
| Real erroneous flagged at 5% false alarms (333) | 18.3% [13.7, 23.6] | **26.7% [21.3, 32.6]** | 2.1% / 2.4% | 0.0% / 1.2% |
| Same, at 10% false alarms | 24.9% | 37.8% | 3.6% / 7.2% | 0.6% / 3.3% |
| Same, at 1% false alarms | 9.9% | 16.8% | 0.6% / 0.0% | 0.0% / 0.9% |
| Same, 5%, articles outside the pairs (204) | 16.2% | 24.0% | 2.9% / 2.0% | 0.0% / 0.0% |
| Pairs: erroneous below its correction by > 0.05 (88) | 1.1% | 3.4% | 0% / 0% | 0% / 0% |
| Faithful Injected flagged at 0.5 | 0.5% | 15.0% | 61% / 92% | 99% / 99% |
| Benchmark AUC Injected / Natural | 0.995 / 0.996 | 0.980 / 0.996 | 0.500 / 0.881 (per sentence 0.495 / 0.884) | 0.488 / 0.614 (per sentence 0.489 / 0.615) |

Summary-only control (n-gram classifier, no article): correction above the erroneous summary in 0.477 of 88 pairs
(chance 0.5).

## Conclusions

1. **General Hebrew NLI models do not do this task**: chance on the Injected benchmark and 0-2% of real errors at a
   5% false-alarm rate, whole or per sentence. The verifier's training is what makes detection possible.
2. **Scoring sentence by sentence raises the released verifier's real-error detection from 18.3% to 26.7% at the
   same 5% false-alarm rate, with no training** (37.8% at 10%). At the fixed 0.5 threshold it flags 15% of faithful
   summaries, so thresholds must be set per scoring mode. This is a free baseline that trained variants
   (experiments 4, 6, 9) must beat.
3. No model, whole or per sentence, separates an erroneous summary from its one-sentence correction (0-3.4%): the
   single-error limit on real pairs is shared by all scorers.
4. The real pairs carry no summary-only shortcut (n-gram control at chance).

## Files

- `real_cv_summary.md`, `real_cv_results.csv`: whole-summary scoring, all measures with bootstrap intervals.
- `real_cv_summary_sentmin.md`, `real_cv_results_sentmin.csv`: per-sentence scoring.
- `scores_*.jsonl`: raw scores (key, probability) per model and scoring mode.
- `logs/`: queue I step and console logs.
- The summary-only encoder (Mac run) is in `../summary_only/`.
