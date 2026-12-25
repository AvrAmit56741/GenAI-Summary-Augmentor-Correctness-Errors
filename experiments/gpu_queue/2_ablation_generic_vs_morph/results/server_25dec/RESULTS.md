# Experiment 2 results, all 3 seeds: generic vs Hebrew-specific vs both, pairwise design (server, 24-25 Dec 2026)

Pairwise-margin training from the released verifier, three arms that differ only in which file the 2,000 sparse
pairs come from; seeds 42, 13, 7 (9 models). Seed 42 was committed on 24 Dec (`../server_24dec/`); this folder holds
the complete set, with tables recomputed over all 9 models.

| Arm | Pairs from | Kind of injected error |
|---|---|---|
| `PA1` | `train_A1_generic.csv` | generic families only |
| `PA2` | `train_A2_morph.csv` | Hebrew-specific families only |
| `PA3` | `train_A3_both.csv` | both |

Training (`code/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py`, called by `code/.../run.sh`
as `./run.sh pairwise PA<n> <seed>`): 2,000 pairs, 3 epochs, LR 1e-5, initialised from the released verifier; best
checkpoint by held-out selection pairs (curves in `training_logs/<arm>_seed<s>.jsonl`, config and final metrics in
`models/verifier_<arm>_seed<s>/`). Seed 42 on queue H (24 Dec); seeds 13 and 7 on queues P (RTX 6000 Ada) and O (RTX
4090); then `./run.sh evaluate` and the matched false-alarm test (queue O, done 03:51 on 25 Dec).

## Main numbers (mean over 3 seeds, range over seeds in parentheses)

Held-out articles (`eval_balanced_heldout.csv`), primary measure: share of pairs whose copy scores lower than its own
original by more than 0.05.

| Test | Target | released | PA1 generic | PA2 Hebrew-specific | PA3 both |
|---|---|---|---|---|---|
| One error, Hebrew-specific families (259 pairs) | | 0.093 | 0.113 (0.100-0.120) | **0.427** (0.398-0.467) | 0.353 (0.351-0.355) |
| Generic families (158) | | 0.171 | 0.530 (0.506-0.544) | 0.348 (0.310-0.380) | **0.534** (0.500-0.557) |
| 1-4 errors, all (1,199) | above released | 0.514 | 0.632 (0.624-0.643) | 0.667 (0.648-0.700) | **0.706** (0.685-0.717) |
| 1-4 errors without negation (673) | | 0.247 | 0.408 | 0.513 | **0.543** |
| Paired AUC, 1-4 errors | | 0.799 | 0.851 | 0.859 | **0.882** |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | 0.263 | 0.467 | 0.425 (all fail) |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 | 0.037 | 0.059 (0.052-0.072) **fail** | 0.038 |
| Benchmark AUC Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.998 / 0.994 | 0.996 / 0.995 | 0.999 / 0.994 |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.610 | 0.602 | 0.626 (all fail) |
| Injected AUC, wrong article / no article | near 0.5 | 0.960 / 0.946 | 0.852 / 0.854 | 0.866 / 0.843 | 0.906 / 0.911 |
| Real erroneous summaries flagged at 5% false alarms (333) | | 18.0% | 15.0-17.4% | **25.5-29.7%** | 24.0-25.5% |
| 88 real pairs: erroneous below its correction (any margin) | 0.5 = chance | 0.625 | 0.534 | 0.553 | 0.576 |

## Conclusions and the evidence for each

| # | Claim | Evidence |
|---|---|---|
| 1 | Hebrew-specific errors are learnt only from Hebrew-specific pairs: one Hebrew-specific error 0.427 (PA2) vs 0.113 (PA1) and 0.093 (released); seed ranges do not overlap. Now on 3 seeds, so the seed-42 result of 24 Dec holds. | `tables/retrain_v2_summary.md` primary table, column `hebrew_specific`; per seed `eval/sparse_eval_retrain_v2_PA*_seed*_by_family.csv` |
| 2 | Generic errors are learnt from generic pairs: 0.530 (PA1) / 0.534 (PA3) vs 0.348 (PA2). Each family mainly teaches itself. | same table, column `generic` |
| 3 | Training on both is best overall: 1-4 errors 0.706, paired AUC 0.882, without giving up the generic families. | same table, columns `all`, paired AUC table |
| 4 | Only the arms with Hebrew-specific pairs move the real errors: at the same 5% false-alarm rate PA2 flags 25.5-29.7% and PA3 24.0-25.5% of the 333 real erroneous summaries, against 18.0% for the released model; PA1 (generic only) is no better than released (15.0-17.4%). | `eval/real_errors_matched_fpr_PA*_seed*.txt`, line "false alarms 5%, all" |
| 5 | But the ranking of real pairs stays near chance (0.53-0.58) and below the released model (0.625): the models flag more real errors, not because they separate an erroneous summary from its own correction. | `tables/acceptance_summary.md`, row "88 real pairs ... (any margin)" |
| 6 | Every arm fails the two-sources test (0.60-0.63 < 0.75) and the one-edit test (< 0.50); PA2 also exceeds the false-alarm limit (0.059). | `tables/acceptance_summary.md` |
| 7 | The models still score injected copies well with the wrong article or no article (0.84-0.91): part of what they learnt does not use the article. | `tables/acceptance_summary.md`, rows "wrong article" / "no article"; `eval/acceptance_retrain_v2_*.json` |

## Files

- `tables/`: acceptance and held-out summaries (`acceptance_summary.md`, `retrain_v2_summary.md`, and their `.csv`).
- `eval/`: every evaluation output per model (benchmark, held-out pairs by family, two sources, k-sensitivity, matched
  false alarms on real errors); ids and scores only. `scores/`: copies in the layout the evaluation scripts read.
- `models/verifier_<arm>_seed<s>/`: `config.json`, `all_results.json`, `training_log.jsonl` (no weights; the weights
  stay on the server). `training_logs/`: training curves and console logs.
- `logs/`: queues H, P, O. `runner/`: queue scripts. `code/`, `CODE_COMMIT.txt`: the code that ran.
