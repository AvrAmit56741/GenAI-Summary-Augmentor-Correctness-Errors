# Experiment 7, released recipe on one part of the data: CI seeds 13 and 7, GPU server, 26 Dec

`CI` (Hebrew-article rows only) seed 42 and `CN` seed 42 are in `../server_24dec/`. This folder adds `CI` seeds 13 and
7, so `CI` has three seeds next to the three `CJ` seeds of experiment 8. The tables in `tables/` hold all of them.

## Setup

| Item | Value |
|---|---|
| Base model | `dicta-il/neodictabert` |
| Algorithm | the released recipe (binary cross-entropy, Hugging Face Trainer), scripts in `code/experiments/gpu_queue/released_recipe/` |
| Data | `7_verifier_released_recipe_clean/train_CI.csv`: 7,767 Hebrew-article rows of the released training file (4,499 unfaithful, 3,268 faithful, 1,490 articles), selection on `validation_CI.csv` (496 rows). No row is on an article of the real erroneous summaries, the benchmark, the released test split or the held-out pairs. Checksums and columns of the released-recipe data folder: `DATA_CHECKSUMS_AND_COLUMNS.txt` |
| Hyperparameters | the released recipe, 1,140 optimizer steps for every arm (`../../released_recipe/README.md`), seeds 13 and 7 |
| Hardware and time | RTX 4090 and RTX 6000: 61-64 min per training, 23 min evaluation (`logs/queue_W*.steps_log.txt`) |

## Acceptance tests (`tables/acceptance_results.csv`)

| Test | Target | released | CI s42 | CI s13 | CI s7 | CJ (3 seeds, exp 8) |
|---|---|---|---|---|---|---|
| Benchmark AUC, Injected | at least 0.98 | 0.995 | 0.997 | 0.995 | 0.998 | 0.996-0.998 |
| Benchmark AUC, Natural | at least 0.98 | 0.995 | **0.682** | **0.747** | **0.752** | pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | 0.192 | 0.164 | 0.243 | 0.192-0.229 |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.557 | 0.549 | 0.559 | 0.559-0.579 |
| Injected AUC with the wrong article | near 0.5 | 0.960 | 0.975 | 0.954 | 0.980 | 0.964-0.984 |
| Injected AUC with no article | reported | 0.946 | 0.991 | 0.983 | 0.983 | 0.965-0.977 |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 | 0.009 | 0.006 | 0.002 | 0.008-0.058 |
| Real erroneous flagged at 0.5, all 333 | reported | 0.075 | 0.066 | 0.042 | 0.057 | 0.060-0.198 |
| Held-out pairs, copy below its original by > 0.05 | above released | 0.514 | 0.526 | 0.524 | 0.527 | 0.495-0.601 |
| Paired AUC, 1-4 errors | reported | 0.799 | 0.822 | 0.811 | 0.807 | 0.793-0.833 |

## Real errors at a matched false-alarm rate (rule 1)

| Threshold set on | false alarms | released | CI s42 | CI s13 | CI s7 | CJ s42 / s13 / s7 |
|---|---|---|---|---|---|---|
| all 639 faithful Injected | 5% | 18.0% | 17.7% | 9.9% | 15.6% | 16.8% / 14.1% / 14.7% |
| original references only | 5% | 11.1% | 12.6% | 6.3% | 11.7% | 16.5% / 9.3% / 10.8% |

## Conclusions

| Claim | Evidence |
|---|---|
| Training only on the Hebrew-article rows does not make the verifier read the article: it separates Injected summaries as well with the wrong article (0.95-0.98) or with no article (0.98-0.99). The routing shortcut the reviewers suspected is not caused by mixing the two data sources. | acceptance table, three seeds |
| Without the translated rows, the Natural part of the benchmark drops to AUC 0.68-0.75 on all seeds; the Natural skill comes from those rows. | `auc_natural` |
| `CI` flags no more real errors than the released verifier at the same false-alarm rate (9.9-17.7% against 18.0%), like `CJ`. Sparse-error detection is not changed by which part of the released data is used. | `eval/real_errors_matched_fpr_CI_seed*.txt` |

## Files

`tables/`, `scores/` (per-item scores of all CI, CJ, CN seeds and the released verifier), `eval/` (CI evaluation files;
CSV files without the text columns), `models/verifier_CI_seed13|7/` (configuration, results, trainer states, file list;
weights stay on the server), `training_logs/`, `logs/`, `runner/`, `code/`, `ENVIRONMENT.txt`, `CODE_COMMIT.txt`.
