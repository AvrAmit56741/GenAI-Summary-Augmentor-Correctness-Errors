# Experiment 6, pairwise training from the base encoder: SPW seed 42 (the gate run), GPU server, 26 Dec

`SPW` seed 42 is step 1 of the README's run order: the first model of this experiment trained from
`dicta-il/neodictabert` (not from the released verifier). If it had stopped at the training gate or scored below 0.95
AUC on the Injected part of the benchmark, the other from-scratch arms would not have been run. **It passed**, so
SCE, SPWF, STKPWF seed 42 and seeds 13 and 7 of all four arms are queued. `CPWF` seed 42 is in `../server_24dec/`.

## Setup

| Item | Value |
|---|---|
| Start model | `dicta-il/neodictabert` (base encoder; no model in this run has seen the released verifier's training file) |
| Algorithm | `code/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py`, arm `SPW` of `code/.../6_from_scratch_pairwise_token/run.sh`: per training pair, cross-entropy on (article, faithful), (article, copy), (other article, faithful), one Natural row and a dense negative every second step, plus the margin max(0, 2 - (z(faithful) - z(copy))). No extra faithful summary, no token-level loss |
| Data | `6_verifier_retrain_balanced_errors/train_B2.csv`: 4,000 pairs (1,000 each with one to four errors, from 515 reference summaries), 10,000 Natural rows, 1,500 dense negatives. Selection on `validation_pairs.csv` (400 pairs); `eval_balanced_heldout.csv` read only by the evaluation. Checksums and columns: `DATA_CHECKSUMS_AND_COLUMNS.txt` |
| Hyperparameters | 3 epochs (12,000 steps, 3,000 updates of 4 steps), learning rate 2e-5, warm-up 10% then linear decay, weight decay 0.01, gradient clipping 1.0, max length 4096, training gate at step 2,000, selection every 1,000 steps by mean paired AUC on the selection pairs, seed 42 |
| Selected model | step 9,000 (selection paired AUC 0.896); full curve with `faithful_flagged` and `natural_accuracy` per report in `training_logs/SPW_seed42.jsonl` |
| Hardware and time | RTX 6000 Ada 48 GB: 174 min training, 11 min evaluation (`logs/queue_X1.steps_log.txt`) |
| First try | started 08:33 and was killed at step 8,000 when the home-folder disk quota was reached (10:30); its partial logs are in `logs/first_try_killed_by_disk_quota/`. The run was restarted from the beginning at 11:00 after space was freed |

## Acceptance tests (`tables/acceptance_results.csv`)

| Test | Target | released | SPW s42 | CPWF s42 (for comparison) |
|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 (gate: 0.95) | 0.995 | **0.989 pass** | 0.999 |
| Benchmark AUC, Natural | at least 0.98 | 0.995 | 0.995 | 0.995 |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | **0.515 pass** | 0.559 |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.598 | 0.622 |
| Injected AUC with the wrong article | near 0.5 | 0.960 | 0.891 | 0.862 |
| Injected AUC with no article | reported | 0.946 | 0.936 | 0.746 |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 | 0.167 | 0.059 |
| Real erroneous flagged at 0.5, all 333 | reported | 0.075 | 0.324 | 0.249 |
| Held-out pairs, copy below its original by > 0.05 (1-4 errors) | above released | 0.514 | 0.691 | 0.740 |
| same, one error | reported | 0.332 | 0.563 | 0.596 |
| same, one error, Hebrew-specific | reported | 0.093 | 0.405 | 0.402 |
| Paired AUC, 1-4 errors | reported | 0.799 | 0.870 | 0.908 |

The matched false-alarm scoring on the 333 real erroneous summaries (rule 1) runs when all exp 6 models are finished;
until then the 0.324 flagged at 0.5 must not be read as better detection, because it comes with 16.7% false alarms.

## Conclusions

| Claim | Evidence |
|---|---|
| A verifier trained from the base encoder with the pairwise margin, without the released model or its dense training file, reaches the benchmark (Injected 0.989, Natural 0.995) and passes the one-edit test (0.515). The gate of the README is passed. | acceptance table, `scores/acceptance_retrain_v2_SPW_seed42.json` |
| Its Injected AUC without any article stays high (0.936, released 0.946): the summary-only signal comes from the injected text itself, not from the dense recipe of the released verifier (the README's reading of this row). | row "no article" |
| It does not depend on the article much more than the released verifier (wrong article 0.891) and has many false alarms at 0.5 (16.7%). | acceptance table |
| One seed only; SCE (the cross-entropy control) and the other arms decide whether the objective matters. | queued |

## Files

`tables/` (all models scored in the exp 6 copy of the repository), `scores/` (per-item scores of SPW seed 42 and the
released verifier), `eval/` (per-item evaluation files), `models/verifier_SPW_seed42/` (configuration, results and
file list; weights stay on the server), `training_logs/`, `logs/`, `runner/` (shared exp 5/6 task list and queues
X1-X3), `code/`, `ENVIRONMENT.txt`, `CODE_COMMIT.txt`.
