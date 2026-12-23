# Results: retrain the verifier on sparse errors

> **Status, 23 Dec 2026 (evening).** The acceptance tests were never run on these six models, so they have test-split
> numbers only and their effect on real errors and on the diagnostic tests is unknown. Later analysis of the ablation
> runs that share these settings (one epoch, 500 warm-up steps, checkpoint by F1) found that those models did not learn
> the edit (`experiments/verifier_ablation_morph_vs_generic/README.md`), so these runs may be under-trained too. A second
> design exists (`../../finetune/run_v2.sh`) and has not been run. To settle the question, score R1 to R3 with
> `../../evaluate/run_evaluation.sh`; reviewers of 23 Dec ask for exactly this.

Trained 22–23 Dec 2026. All six runs in `../../README.md` finished one full epoch. The acceptance tests
(`../../evaluate/run_evaluation.sh`) have **not** been run yet, so this file reports training-time results only: the
validation set of each run and the released test split (`1_binary_verifier_RELEASED_041225/test.csv`, 2,918
rows, the same for every run).

## What was run

| Run | Train file | Validation file | Seed | Purpose |
|---|---|---|---|---|
| R0 | released `train.csv` (18,238) | released `validation.csv` (2,239) | 13 | seed noise of the released setup |
| R1 | `train_R1.csv` (21,125) | `validation_sparse.csv` (2,758) | 42 | sparse errors, no wrong-article rows |
| R2 | `train_R2.csv` (22,125) | `validation_sparse.csv` (2,758) | 42, 13, 7 | proposed model |
| R3 | `train_R3.csv` (17,670) | `validation_sparse.csv` (2,758) | 42 | one-error negatives only |

Settings: `../../finetune/hyperparameters.args` (dicta-il/neodictabert, lr 2e-5, effective batch 16, 1 epoch,
max length 4,096, warmup 500, weight decay 0.01, evaluation and checkpoint every 500 steps, best checkpoint by
`eval_f1`). Environment: transformers 4.49.0, torch 2.6.0.

## Results on the released test split

F1, precision and recall are for the `entailment` (faithful) class, as in the released model card. AUC uses
`prob_entailment`. "Faithful flagged" = faithful summaries predicted as errors; "errors missed" = erroneous
summaries predicted faithful (1,218 faithful, 1,700 erroneous rows).

| Model | Accuracy | F1 | Precision | Recall | AUC | Faithful flagged | Errors missed |
|---|---|---|---|---|---|---|---|
| Released model (4 Dec 2025) | 0.966 | 0.960 | 0.949 | 0.971 | – | – | – |
| **R0** seed 13 | **0.971** | **0.965** | 0.959 | 0.971 | **0.994** | 2.9% | 3.0% |
| R1 seed 42 | 0.876 | 0.839 | 0.916 | 0.775 | 0.957 | 22.5% | 5.1% |
| **R2** seed 42 | 0.837 | 0.768 | 0.947 | 0.646 | 0.858 | 35.4% | 2.6% |
| **R2** seed 13 | 0.841 | 0.768 | 0.982 | 0.631 | 0.856 | 37.0% | 0.8% |
| **R2** seed 7 | 0.837 | 0.770 | 0.933 | 0.655 | 0.873 | 34.5% | 3.4% |
| R2 mean (range) | 0.838 (0.837–0.841) | 0.769 (0.768–0.770) | – | 0.644 (0.631–0.655) | 0.862 (0.856–0.873) | 35.6% (34.5–37.0) | 2.3% (0.8–3.4) |
| R3 seed 42 | 0.679 | 0.684 | 0.580 | 0.834 | 0.854 | 16.6% | 43.2% |

Numbers: `all_runs_summary.csv` and `test_error_rates.csv`.

## Validation during training

Each run was validated at step 500 and step 1,000. R0 uses the released validation file, R1–R3 use
`validation_sparse.csv`, so R0's validation numbers are not comparable with the others.

| Model | Steps | Step 500 acc / F1 | Step 1,000 acc / F1 | Train loss, first 50 → last 100 steps |
|---|---|---|---|---|
| R0 seed 13 | 1,139 | 0.820 / 0.735 | 0.969 / 0.963 | 0.68 → 0.10 |
| R1 seed 42 | 1,320 | 0.791 / 0.696 | 0.862 / 0.797 | 0.70 → 0.28 |
| R2 seed 42 | 1,382 | 0.839 / 0.705 | 0.882 / 0.798 | 0.68 → 0.37 |
| R2 seed 13 | 1,382 | 0.866 / 0.771 | 0.885 / 0.799 | 0.65 → 0.36 |
| R2 seed 7 | 1,382 | 0.847 / 0.711 | 0.882 / 0.799 | 0.69 → 0.35 |
| R3 seed 42 | 1,104 | 0.626 / 0.600 | 0.667 / 0.630 | 0.70 → 0.33 |

The full loss, learning-rate and gradient-norm curves (every 10 steps) are in each run's
`training_curve.csv`; validation metrics are in `validation_history.csv`.

## Conclusions

1. **The setup reproduces the released model.** R0 (released data, new seed) scores 0.971 accuracy and 0.965 F1 on
   the test split against the released 0.966 and 0.960. The seed-to-seed difference is about 0.005.
2. **R2 is stable across seeds.** Its three seeds are within 0.004 accuracy and 0.002 F1 of each other on the test
   split, so the differences below are not seed noise.
3. **On the released test split, every sparse-error model is worse than R0, by far more than the seed difference.**
   R2 loses 0.13 accuracy and 0.20 F1. The loss is almost all false alarms: R2 flags 35.6% of faithful test
   summaries as errors (R0: 2.9%) while missing few errors (2.3%). The test split comes from the same
   heavily-edited data as the released training set, so some drop was expected, but the false-alarm rate is a
   warning for the acceptance test "false alarms on faithful rewrites, at most 5%".
4. **One-error negatives alone (R3) do not work.** R3 misses 43% of the erroneous test summaries and reaches only
   0.667 accuracy on its own validation set.
5. **R1 (no wrong-article rows) sits between R0 and R2.** It has fewer false alarms than R2 (22.5% vs 35.6%) and a
   higher test AUC (0.957 vs 0.862). That points to the wrong-article rows as a main cause of R2's false alarms.
6. **The hypothesis is not decided (still true on 23 Dec; see the status note at the top).** It concerns single-edit sensitivity, use of the article and benchmark
   AUC, and those are measured by the acceptance tests (`../../evaluate/run_evaluation.sh`), which still need to be run on these
   six models.

## Caveats

- **The saved models are the step-1,000 checkpoints.** Validation ran only at steps 500 and 1,000, and step 1,000
  scored best in every run, so `load_best_model_at_end` kept it; the last 9–28% of steps are not in the saved
  weights. The released run used the same settings.
- **Batch layout and GPU differ between runs.** R0, R1, R3 and R2 seed 42 ran on RTX 4090s (24 GB) with batch
  1 × accumulation 16, because 2 × 8 ran out of memory there. R2 seeds 13 and 7 ran with 2 × 8 on an RTX 6000 Ada,
  like the released model. The effective batch is 16 everywhere.
- **R2 seed 13 was preempted** by the cluster at step ~578 and resumed from `checkpoint-500` (optimizer, scheduler
  and data order restored). Its `train_loss` in `all_results.json` (0.26) covers only the resumed part; use
  `training_curve.csv` instead. The log before the preemption is `train_log_before_preemption.txt`.
- **Data fix for R1 and R3.** `validation_sparse.csv` and `train_R2.csv` have a `summary_doc_id` column that
  `train_R1.csv` and `train_R3.csv` lack, and `datasets` refuses to load files whose columns do not match. The
  column was added to both train files, filled with `not_applicable`; every original column was verified
  identical. Training reads only `premise`, `hypothesis` and `label`. The training script in the repo now reads
  only those three columns, so the current version needs no such fix.
- **Older `validation_sparse.csv`.** These runs used the version built before commit 37c4e2b's builder change, which
  took sparse validation rows from all validation articles. The current builder uses 40% of them for
  `validation_sparse.csv` and keeps the other 60% for `eval_sparse_heldout.csv`. So for these six models, that
  held-out file is not fully unseen: its articles took part in checkpoint selection. The effect is small (the
  choice was only between steps 500 and 1,000, and step 1,000 won in every run) but it should be reported with
  any held-out result. The train files are unchanged by that commit.
- **Data rebuild.** The sparse files were rebuilt on the GPU server with the builder (seed 13). Train-file counts
  match `build_report.txt` exactly; in `validation_sparse.csv` (the older version) the 300 single-error rows differ
  by one row in four families (see `data_build/build_report_server_rerun.txt`), probably a pandas version difference.
- **The confirmation prompt.** `dicta-il/neodictabert` asks to run its custom code and the training script at the
  time could not answer, so the runs used `runner/run_queue.sh`, which answers yes and otherwise runs the same
  command (the current script sets `trust_remote_code=True` instead).

## Files

```
results/training/
  README.md                    this file
  all_runs_summary.csv         one row per model: settings, steps, runtime, validation and test metrics
  test_error_rates.csv         test-split false-alarm and miss rates, AUC
  runs/verifier_<run>_seed<seed>/
    all_results.json, eval_results.json, train_results.json, predict_results.json
    trainer_state.json         full Trainer log history (loss, lr, grad norm, eval) and best checkpoint
    training_curve.csv         training log every 10 steps
    validation_history.csv     validation metrics at steps 500 and 1,000
    training_info.txt, training_info_args.json, config.json
    predictions_test.csv       per-row test predictions and probabilities; index = row of test.csv
    train_log.txt              training output (progress bars removed)
    wandb_summary.json         final Weights & Biases summary (run id in all_runs_summary.csv)
  data_build/                  builder output from the rerun on the server
  run_logs/                    queue log, notes, launcher and tmux logs
  runner/                      scripts that ran the queues (resume after preemption: run_queue2.sh)
```

Not included: the model weights (1.4 GB each) and article text in the predictions; both stay on the training
server. Home paths, user and account names were replaced with placeholders.
