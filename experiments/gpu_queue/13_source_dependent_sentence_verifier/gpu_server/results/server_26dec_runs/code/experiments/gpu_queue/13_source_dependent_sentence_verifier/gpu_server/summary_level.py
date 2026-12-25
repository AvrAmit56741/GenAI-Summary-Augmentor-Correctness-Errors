"""A summary-level score from the sentence verifier: the lowest sentence score of the summary.
Usage: summary_level.py <outputs folder> [arm prefix ...]
For each run that wrote faithful_sent_step*.csv and real sentence scores: the threshold is set so that 5% (and 10%) of the faithful
reference summaries are flagged, and the real summaries with a screened error are counted at that threshold. Fold arms use the
held-out-fold scores, so every real summary is scored by a model that did not train on its article."""
import sys, glob, os, numpy as np, pandas as pd
ROOT = sys.argv[1]; arms = sys.argv[2:] or ["four_row", "two_row", "two_row_ce", "two_row_matched", "no_margin", "no_unrelated", "clean_cj", "clean_two_row", "clean_swap", "clean_robust", "clean_robust_a", "clean_robust_b", "clean_swap_a", "clean_swap_b", "clean_fam_generic_two_row", "clean_fam_hebrew_two_row", "clean_fam_generic", "clean_fam_hebrew", "clean_fam_both", "nli_start", "nli_start_two_row", "nli_fam_generic", "nli_fam_hebrew", "nli_fam_both", "four_row_fluent", "fam_generic", "fam_hebrew", "fam_both", "real_sent", "real_both", "qwen_four_row"]
last = lambda d, pat: (sorted(glob.glob(f"{d}/{pat}"), key=lambda s: int(s.split("step")[1][:-4])) or [None])[-1]
auc = lambda pos, neg: float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
print("| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |\n|---|---|---|---|---|---|---|")
for arm in arms:
    out = []
    for d in sorted(glob.glob(f"{ROOT}/{arm}_*")):
        if not os.path.basename(d)[len(arm) + 1:].split("_")[0].startswith(("seed", "fold")): continue
        f, held, full = last(d, "faithful_sent_step*.csv"), last(d, "real_sent_heldout_step*.csv"), last(d, "real_sent_all_step*.csv")
        if not (f and (held or full)): continue
        fa = pd.read_csv(f).groupby("sid").p.min().values; g = pd.read_csv(held or full).groupby("sid"); m = g.p.min().values      # every run has its own threshold, from its own scores of the faithful summaries
        hit = np.array([x.y.values[int(np.argmin(x.p.values))] == 1 for _, x in g]); out.append((len(m), (m < np.quantile(fa, .05)).sum(), (m < np.quantile(fa, .10)).sum(), auc(fa, m), hit.sum()))
    if not out: continue
    o = np.array(out, float); fold = arm.startswith("real_") or "real_pairs" in arm
    if fold: n = o[:, 0].sum(); row = (int(n), f"{100 * o[:, 1].sum() / n:.1f}%", f"{100 * o[:, 2].sum() / n:.1f}%", f"{np.average(o[:, 3], weights=o[:, 0]):.3f}", f"{100 * o[:, 4].sum() / n:.1f}%")      # folds: the held-out summaries of all folds together
    else: rng = lambda c: f"{100 * (o[:, c] / o[:, 0]).min():.1f}-{100 * (o[:, c] / o[:, 0]).max():.1f}%"; row = (int(o[0, 0]), rng(1), rng(2), f"{o[:, 3].mean():.3f}", rng(4))      # seeds: the range over seeds
    print(f"| {arm} | {len(out)} | {row[0]} | {row[1]} | {row[2]} | {row[3]} | {row[4]} |")
print("\nThe faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).")
