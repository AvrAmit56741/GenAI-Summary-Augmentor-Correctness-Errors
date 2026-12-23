# GPU queue on the server, 23-24 Dec 2026: snapshot of finished results

**Snapshot of 24 Dec 2026, 00:55. Runs are still going.** This folder holds the setup (`runner/`, `RUN_NOTES.md`),
the step logs (`logs/`) and the training metadata of every finished model (`models/`, no weights). Scores and
tables of finished models are where the evaluation writes them:

- experiment 1 (first-design models): `experiments/verifier_retrain_sparse_errors/results/acceptance_summary.md`
  and `paper/results/eval/*_R{0,1,2}_seed*`
- experiment 8 (released recipe on clean data): `experiments/gpu_queue/released_recipe/results/acceptance_summary.md`
  and `paper/results/eval/*_CJ_seed42*`

Code: branch `updatev1` at `e9221b1` plus the three fixes later committed as `e7c23fd` and `bf80135`
(CUDA in `run_eval.device()`, `kendalltau(...)[0]`, no crash in `exp_k_sensitivity.py` when no reference is accepted).

## State at the snapshot

| Experiment | Finished | Running or waiting |
|---|---|---|
| 1, score the first-design models | R0, R1, R2 seeds 13, 42, 7 (full evaluation); matched false alarms for R0, R1 | R3 evaluation; matched false alarms for R2, R3 |
| 8, released recipe on clean data | `CJ` seed 42 (trained and fully evaluated); `CJ` seed 13 trained | `CJ` seed 7 training; evaluation of seeds 13 and 7 |
| 9, training on real errors | `INJ` control, `RPI` folds 0, 1, 2 (training only) | `RPI` folds 3, 4, `RP` folds 0-4, the out-of-fold evaluation |
| 6, `CPWF` seed 42 | | training (started 00:45, about 7 hours) |
| 4, `PWF` seed 42 | | after `CPWF` |
| 7, `CI` and `CN` seed 42 | | after the `CJ` seeds on the RTX 4090 |

## Results so far (one seed each unless stated)

| Test | Target | Released | R0 | R1 | R2 (3 seeds) | `CJ` 42 |
|---|---|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 | 0.997 | 0.896 | 0.580 | 0.997 |
| Benchmark AUC, Natural | at least 0.98 | 0.995 | 0.995 | 0.993 | 0.993 | 0.995 |
| One edit flagged at 5% false alarms | at least 0.50 | 0.179 | 0.221 | 0.121 | 0.333 | 0.229 |
| Two sources AUC | at least 0.75 | 0.556 | 0.568 | 0.526 | 0.503 | 0.559 |
| Injected AUC, wrong article | near 0.5 | 0.960 | 0.989 | 0.802 | 0.527 * | 0.975 |
| False alarms, faithful Injected (0.5) | at most 0.05 | 0.005 | 0.008 | 0.574 | 0.981 | 0.058 |
| Real erroneous summaries flagged (0.5), 333 | reported | 0.075 | 0.114 | 0.580 | 0.953 | 0.198 |
| Real erroneous flagged at 5% false alarms (threshold on faithful Injected) | reported | 0.180 | 0.330 | 0.057 | not yet | 0.168 |
| Held-out one-error copy below its original by > 0.05 | above released | 0.332 | 0.392 | 0.327 | 0.002 | 0.427 |

\* R2 scores every summary about the same (faithful Injected flagged 98%; paired AUC 0.51), so its wrong-article
AUC near 0.5 is collapse, not use of the article.

Reading:

1. **First-design retraining failed, now measured on every test.** R1 trades the Injected benchmark (0.896) and
   false alarms (57%) for flagging more, and at a matched false-alarm rate catches fewer real errors than the
   released model (5.7% against 18.0%). R2 collapsed in all three seeds (flags nearly everything; one-error pairs
   not separated). This closes the "retraining was never evaluated" objection with a negative result.
2. **Removing the 74 real-error articles from training (CJ 42) keeps the benchmark** (0.997 / 0.995) and the test
   split (accuracy 0.969 against 0.966). At threshold 0.5 it flags more real errors (19.8%) but also more faithful
   summaries (5.8%); at the same 5% false-alarm rate it catches 16.8% against 18.0%: no real gain.
3. **Seed spread on real errors is large.** R0 (released data, new seed) catches 33.0% at 5% false alarms, CJ 42
   16.8%, the released model 18.0%; both thresholds lie very close to 1 (0.991-0.996). The three CJ seeds will give
   the spread; until then the real-error number at a matched false-alarm rate should be read with that caution.
4. No model so far closes A2 (real errors), A3 (one edit at 5% false alarms, target 0.50) or A4 (wrong article,
   two sources).
Logs: `*.log` files were renamed to `*_log.txt` (the repository ignores `*.log`); the tmux logs (progress bars, several MB) stay on the server.
