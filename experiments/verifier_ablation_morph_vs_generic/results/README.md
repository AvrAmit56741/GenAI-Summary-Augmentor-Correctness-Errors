# Result format (second design, 23 Dec)

`../evaluate/run_evaluation.sh` writes `ablation_v2_summary.md` and `ablation_v2_results.csv`: per run and seed, for
the groups k1, k2, k3, k4, all, hebrew_specific, generic, negation, the columns `pm_<group>` (primary: share of pairs
in which the erroneous copy scores more than 0.05 below its own original), `pauc_<group>` (paired AUC),
`auc_<group>` and `rate_<group>` (unpaired, secondary), plus `article_share_of_variance`. The summary ends with the
planned comparisons and the stage-1 verdict. Row scores are in `scores/`.

`failed_run_23dec/` holds the row scores of the first, void run and of its diagnosis. The first design's format is
in git history.
