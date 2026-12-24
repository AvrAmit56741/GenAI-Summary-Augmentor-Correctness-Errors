"""A summary-level score from the sentence verifier: the lowest sentence score of the summary.
Usage: summary_level.py <outputs folder> [arm prefix ...]
For each run that wrote faithful_sent_step*.csv and real sentence scores: the threshold is set so that 5% (and 10%) of the faithful
reference summaries are flagged, and the real summaries with a screened error are counted at that threshold. Fold arms use the
held-out-fold scores, so every real summary is scored by a model that did not train on its article."""
import sys, glob, os, numpy as np, pandas as pd
ROOT = sys.argv[1]; arms = sys.argv[2:] or ["four_row", "two_row", "clean_cj", "real_sent", "real_both"]
last = lambda d, pat: (sorted(glob.glob(f"{d}/{pat}"), key=lambda s: int(s.split("step")[1][:-4])) or [None])[-1]
auc = lambda pos, neg: float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
print("| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |\n|---|---|---|---|---|---|---|")
for arm in arms:
    R = []
    for d in sorted(glob.glob(f"{ROOT}/{arm}_*")):
        if not os.path.basename(d)[len(arm) + 1:].split("_")[0].startswith(("seed", "fold")): continue
        f, held, full = last(d, "faithful_sent_step*.csv"), last(d, "real_sent_heldout_step*.csv"), last(d, "real_sent_all_step*.csv")
        if f and (held or full): R.append((pd.read_csv(f).groupby("sid").p.min().values, pd.read_csv(held or full)))
    if not R: continue
    fold = "fold" in arm or arm.startswith("real_")
    groups = [(np.concatenate([a for a, _ in R]), pd.concat([b for _, b in R]))] if fold else R      # folds: one pooled set; seeds: one result per seed
    out = []
    for fa, real in groups:
        g = real.groupby("sid"); m = g.p.min().values; hit = float(np.mean([x.y.values[int(np.argmin(x.p.values))] == 1 for _, x in g]))
        t5, t10 = np.quantile(fa, .05), np.quantile(fa, .10); out.append((len(m), (m < t5).mean(), (m < t10).mean(), auc(fa, m), hit))
    o = np.array(out); rng = lambda c: f"{100 * o[:, c].min():.1f}%" if len(o) == 1 else f"{100 * o[:, c].min():.1f}-{100 * o[:, c].max():.1f}%"
    print(f"| {arm} | {len(R)} | {int(o[0, 0])} | {rng(1)} | {rng(2)} | {o[:, 3].mean():.3f} | {rng(4)} |")
print("\nThe faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).")
