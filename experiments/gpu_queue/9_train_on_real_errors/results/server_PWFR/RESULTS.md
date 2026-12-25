# Experiment 9, PWFR arm: PWF-scale injected pairs plus real pairs, 5 folds, seed 42 (server, 24 Dec 2026)

`PWFR` = the RPI recipe of experiment 9 (injected pairs + the real pairs of the training folds, initialised from the
released verifier) at the scale of experiment 4's PWF: 4,000 injected pairs, 1 epoch, real pairs repeated 8 times
(`PAIRS=4000 EPOCHS=1 PW_EXTRA_REPEAT=8`, see `runner/queue_J.sh`). Out-of-fold: every real item is scored by the
model of the fold that did not train on its article. Folds 0-2 on queue J (RTX 6000 Ada), folds 3-4 on queue J2 (RTX
4090), then `./run.sh evaluate` with `RESULTS_DIR=results_PWFR`. The model folders are named `verifier_RPI_fold<k>_seed42`
because `run.sh RPI` trained them; they are the PWFR models (output folder `outputs_PWFR`).

Compare with the RPI / RP / INJ arms of `../server_5folds/` (same folds, same evaluation, default scale).

## Main numbers (88 real pairs, 333 real erroneous summaries; 95% bootstrap interval over articles)

| Measure | n | released | RPI seed 42 (default scale) | **PWFR seed 42** |
|---|---|---|---|---|
| Pairs: erroneous below its correction by more than 0.05 | 88 | 0.011 | 0.023 | **0.080** [0.023, 0.144] |
| Pairs: erroneous below its correction (any margin) | 88 | 0.625 | 0.591 | 0.523 [0.420, 0.629] |
| Pairs: erroneous flagged at 0.5 | 88 | 0.068 | | 0.432 [0.311, 0.562] |
| Correction flagged at 0.5, summaries with no other recorded error | 22 | 0.045 | 0.273 | 0.318 [0.136, 0.500] |
| Real erroneous flagged at 0.5 | 333 | 0.075 | 0.306 | 0.336 [0.284, 0.395] |
| Real erroneous flagged at 5% false alarms | 333 | 0.183 | 0.318 | 0.276 [0.226, 0.329] |
| Same, without the articles of the pairs | 204 | 0.162 | | 0.265 [0.205, 0.327] |
| Faithful Injected flagged (benchmark), per fold | 639 | 0.005 | | 0.050-0.080 |
| Benchmark AUC Injected / Natural | | 0.995 / 0.996 | | 0.999 / 0.996-0.997 |

Paired difference from the released verifier, pairs below their correction by more than 0.05: **+0.068 [+0.011, +0.138]**.

## Conclusions and the evidence for each

| # | Claim | Evidence |
|---|---|---|
| 1 | PWFR separates an erroneous summary from its own correction more often than the released model (0.080 vs 0.011 with a 0.05 margin; the paired interval excludes 0). | `real_cv_summary.md`, first row and "Paired difference" table |
| 2 | The gain is small and in the range of the default-scale arms of `../server_5folds/` (RPI seeds 0.023-0.080, INJ 0.080-0.114): more injected pairs did not add a clear gain. | `real_cv_summary.md` here and `../server_5folds/real_cv_summary.md` |
| 3 | Without a margin the ranking is at chance (0.523) and below the released model (0.625). | `real_cv_summary.md`, row "any margin" |
| 4 | It flags more real errors (33.6% at 0.5) but also flags 31.8% of the corrections with no other error and 5-8% of faithful benchmark summaries, so at a matched 5% false-alarm rate it reaches 27.6%, below RPI seed 42 (31.8%). | `real_cv_summary.md`, rows at 0.5 and at 5% false alarms, benchmark table |
| 5 | Benchmark quality is kept (AUC 0.999 / 0.996-0.997 in every fold). | `real_cv_summary.md`, "Benchmark sanity per model" |

Overall: no gain over the default RPI recipe; training on 88 real pairs does not teach the verifier to separate real
errors from their corrections, at either scale. One seed only.

## Run problems

Fold 0 ended with rc=1: `tee` could not write its console log when the home disk quota was hit, so the step failed
although training had finished (step 4,584, `saved_best: true`, `training_logs/RPI_fold0_seed42.jsonl`). The model was
finalised by hand and evaluated with the others (NOTE line in `logs/queue_J.steps_log.txt`).

## Files

`real_cv_results.csv`, `real_cv_summary.md` (evaluation output), `scores_*.jsonl` (ids and scores per model),
`models/` (config and metrics, no weights), `training_logs/`, `logs/` (queues J, J2), `runner/`, `code/`, `CODE_COMMIT.txt`.
