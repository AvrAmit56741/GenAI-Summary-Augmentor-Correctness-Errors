# GPU queue on the server, 23-24 Dec 2026

## State on 24 Dec 14:10 (second round, queues E-K)

| Experiment | State | Results and conclusions |
|---|---|---|
| 1, score the six first-design models | done | `1_score_existing_models/results/server_24dec/RESULTS.md` |
| 7, single data part (`CI`, `CN`) | done | `7_single_part_training/results/server_24dec/RESULTS.md` |
| 8, released recipe on clean data (`CJ` x3) | done | `8_released_recipe_clean_seeds/results/server_24dec/RESULTS.md` |
| 9, training on real errors | seeds 42 and 13 done for `INJ`, `RPI`, `RP`; `RPI` seed 7 running (E2); `PWFR` running (J, J2) | `9_train_on_real_errors/results/server_5folds/RESULTS.md` |
| 6, `CPWF` seed 42 | done | `6_from_scratch_pairwise_token/results/server_24dec/RESULTS.md` |
| 4, `PWF` seed 42 | done; seed 13 queued after experiment 2 (K) | `4_pairwise_margin/results/server_24dec/RESULTS.md` |
| 11, baselines on real errors | done (whole summary and per sentence) | `11_baselines_on_real_errors/results/server_24dec/RESULTS.md` |
| 2, `PA2` / `PA1` / `PA3` | `PA2`, `PA1` trained, `PA3` training (H) | |
| 3, 5, 10, 12 | not run (12 needs packages the shared environment lacks) | |

Real erroneous summaries caught at 5% false alarms (released 18.0-18.3%):

| Model | Real errors | One edit at 5% false alarms (target 0.50) | False alarms at 0.5 | Seeds |
|---|---|---|---|---|
| released, per-sentence scoring (no training) | 26.7% | | 15.0% | |
| `CPWF` (exp 6) | 22.2% | 0.559 | 5.9% | 1 |
| `PWF` (exp 4) | 27.3% | **0.538** | **4.1%** | 1 |
| `RPI` (exp 9) | 31.5 / 31.8% | | 2-5% | 2 |
| `RP` (exp 9) | **35.1 / 35.1%** | | 1-4% | 2 |
| HEntailment / HebNLI (exp 11) | 0-2% | | 61-99% | |

Pairwise training (`PWF`) fixes single injected errors and passes the false-alarm target; real pairs (`RP`, `RPI`)
give the most on real errors; no model does both yet. `PWFR` (queues J/J2: 4000 injected pairs, 1 epoch, plus the
real pairs x8, 5 folds, out-of-fold evaluation in `9_train_on_real_errors/results_PWFR` on the server) tests the
combination.

Queues: E (exp 9 seed 13), E2 (exp 9 seed 7), F (`CPWF`, exp 9 `RP` seed 13), G (`PWF`), H (exp 2), I (exp 11),
J/J2 (`PWFR`), K (`PWF` seed 13); scripts in `runner/queue_*.sh`, step logs in `logs/`.

## First round (23-24 Dec night): final state

All queues ended by 03:54 on 24 Dec. Results, raw scores, model metadata (no weights), logs and conclusions are in
each experiment's folder:

| Experiment | State | Results and conclusions |
|---|---|---|
| 1, score the six first-design models | done (R0, R1, R2 x3, R3) | `1_score_existing_models/results/server_24dec/RESULTS.md` |
| 7, single data part (`CI`, `CN` seed 42) | done | `7_single_part_training/results/server_24dec/RESULTS.md` |
| 8, released recipe on clean data (`CJ` seeds 42, 13, 7) | done | `8_released_recipe_clean_seeds/results/server_24dec/RESULTS.md` |
| 9, training on real errors (`INJ`, `RPI` and `RP` folds 0-4) | done | `9_train_on_real_errors/results/server_5folds/RESULTS.md` |
| 6, `CPWF` seed 42 | interrupted at step ~7000 (job cancelled 03:04), no model | `6_from_scratch_pairwise_token/results/server_24dec_interrupted/` |
| 4, `PWF` seed 42 | not started (was queued after `CPWF`) | |
| 2, 3, 5, other setups of 6 | not in this round | |

The evaluation scripts also wrote the same files to their usual places: `experiments/verifier_retrain_sparse_errors/results/`
(experiment 1), `experiments/gpu_queue/released_recipe/results/` (experiments 7 and 8) and `paper/results/eval/`.

Code: branch `updatev1` at `e9221b1` plus the fixes committed as `e7c23fd` and `bf80135` (CUDA in
`run_eval.device()`, `kendalltau(...)[0]`, no crash in `exp_k_sensitivity.py` when no reference is accepted).

## Summary of findings

Real erroneous summaries caught at a 5% false-alarm rate (threshold on faithful Injected summaries; released 18.0%):

| Model | Benchmark Injected / Natural | Real errors at 5% false alarms | Note |
|---|---|---|---|
| released | 0.995 / 0.995 | 18.0% | |
| R0 (released data, seed 13) | 0.997 / 0.995 | 33.0% | seed luck (see `CJ`) |
| R1 | 0.896 / 0.993 | 5.7% | 57% false alarms |
| R2 (3 seeds) | 0.580 / 0.993 | 0.6-6.3% | collapsed |
| R3 | 0.581 / 0.994 | 5.4% | collapsed |
| `CJ` 42 / 13 / 7 (clean data) | 0.996-0.998 / 0.995 | 16.8 / 14.1 / 14.7% | benchmark kept |
| `CI` (Israeli part) | 0.997 / **0.682** | 17.7% | fails Natural |
| `CN` (news part) | **0.597** / 0.996 | 3.3% | fails Injected, collapsed |
| exp 9 `INJ` / `RPI` / `RP` (out-of-fold) | 0.979-0.998 / 0.994-0.997 | 25.8 / 31.8 / **35.1%** | best on real errors |

1. First-design retraining fails (R1-R3); the objection that it was never evaluated is closed with a negative result.
2. The benchmark survives removing the leaked articles (`CJ`, 3 seeds); real-error detection does not improve.
3. Each data part teaches only its own benchmark (`CI`, `CN`).
4. Training on 88 real error pairs roughly doubles real-error detection at the same false-alarm rate, out-of-fold,
   but does not separate an error from its own correction. One seed.
5. Still open: fine discrimination (one edit at 5% false alarms, target 0.50; best 0.21-0.33), two sources,
   pairwise training (experiments 4 and 6).

## This folder

`runner/` (launcher, queues, smoke tests, export scripts), `RUN_NOTES.md` (setup, data, smoke tests), `logs/` (step,
launcher, smoke, data build and validation logs), `models/` (metadata of models finished at the first snapshot).
`*.log` files are renamed `*_log.txt` because the repository ignores `*.log`.
