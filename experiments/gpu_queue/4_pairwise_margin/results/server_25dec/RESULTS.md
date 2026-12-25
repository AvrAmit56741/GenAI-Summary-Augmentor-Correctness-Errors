# Experiment 4 results, 2 seeds: PWF (pairwise margin from the released verifier) (server, 24-25 Dec 2026)

`PWF` = pairwise-margin training on article / faithful summary / injected copy pairs (4,000 pairs, 3 epochs, one extra
faithful summary per step), initialised from the released verifier; best checkpoint by held-out selection pairs.
Seed 42 was committed on 24 Dec (`../server_24dec/`); seed 13 trained on queue K (RTX 6000 Ada) and was evaluated on
queue K2 (the first evaluation on queue K stopped with rc=1 when the home disk quota was hit at 22:17; the rerun on K2 reused the finished score files and rebuilt the tables, rc=0; both logs in `logs/`). This folder holds
both seeds with the tables recomputed over them.

Training: `./run.sh PWF <seed>` (`code/`; seed 42 took 242 min, seed 13 339 min after one restart at 16:28); curves in `training_logs/PWF_seed<s>.jsonl`, config and final
metrics in `models/verifier_PWF_seed<s>/`. Evaluation: `./run.sh evaluate` (the shared
`verifier_retrain_sparse_errors` evaluation) and the matched false-alarm test on the real errors.

## Main numbers

| Test | Target | released | PWF seed 42 | PWF seed 13 | mean |
|---|---|---|---|---|---|
| Benchmark AUC Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.999 / 0.996 | 0.999 / 0.996 | pass |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | 0.538-0.541 (both seeds) | | **0.540 pass** |
| Held-out articles, 1-4 errors: copy below its original by > 0.05 | above released | 0.514 | 0.722-0.725 (both seeds) | | 0.724 |
| Same, one error / one Hebrew-specific error | | 0.332 / 0.093 | | | 0.582 / 0.388 |
| Paired AUC, 1-4 errors | | 0.799 | | | 0.897 |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 | 0.041 pass | **0.103 fail** | 0.072 |
| Real erroneous summaries flagged at 0.5 (333) | | 0.075 | 0.228 | 0.291 | 0.260 |
| Real erroneous flagged at 5% false alarms (333) | | 18.0% | 27.3% | 20.7% | 24.0% |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.621-0.631 | | 0.626 fail |
| Injected AUC, wrong article / no article | near 0.5 | 0.960 / 0.946 | 0.932 / 0.955 | 0.859 / 0.896 | |

## Conclusions and the evidence for each

| # | Claim | Evidence |
|---|---|---|
| 1 | PWF passes the one-edit test on both seeds (0.538-0.541 at 5% false alarms; released 0.179), the only model of experiments 2 and 4 that does. | `tables/acceptance_summary.md`; `eval/retrain_bench_PWF_seed*.txt` |
| 2 | Its gain on held-out injected errors is stable across seeds: 0.722-0.725 vs 0.514, one Hebrew-specific error 0.388 vs 0.093. | `tables/retrain_v2_summary.md`; `eval/sparse_eval_retrain_v2_PWF_seed*_by_family.csv` |
| 3 | The false-alarm cost is seed-dependent: 0.041 (seed 42, pass) vs 0.103 (seed 13, fail). The 24 Dec "passes the false-alarm limit" holds for seed 42 only. | `eval/acceptance_retrain_v2_PWF_seed*.json`; `tables/acceptance_summary.md` range 0.041-0.103 |
| 4 | On real errors it helps at the same false-alarm rate, but by a seed-dependent amount: 27.3% (seed 42) and 20.7% (seed 13) against 18.0% released. | `eval/real_errors_matched_fpr_PWF_seed*.txt`, line "false alarms 5%, all" |
| 5 | It still fails the two-sources test (0.626 < 0.75) and scores injected copies well without the article (0.90-0.96): the summary-only shortcut remains. | `tables/acceptance_summary.md`; `eval/two_sources_summary_retrain_v2_PWF_seed*.csv` |

## Files

`tables/`, `eval/`, `scores/` (ids and scores only), `models/` (config and metrics, no weights), `training_logs/`,
`logs/` (queues G, K, K2), `runner/` (queue scripts), `code/` and `CODE_COMMIT.txt`.
