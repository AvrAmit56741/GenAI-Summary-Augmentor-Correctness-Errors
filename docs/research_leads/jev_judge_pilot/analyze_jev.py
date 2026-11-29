"""Re-analysis of the Jev run from saved scores only (no API calls).

    ~/.cache/morphevalheb_env/bin/python analyze_jev.py   -> jev_analysis.txt, jev_by_error_type.csv

Checks: raw data == scores.csv; AUC per part / source / article-length quartile; paired bootstrap
MorphEvalHeb - Jev (paper grouping: article for MAFAT-Aug, pair for mFACT-He); detection at 5% false
alarms on faithful summaries, overall and per error type; faithful summaries Jev rejects.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "..", "..", "..", "paper", "results", "eval")
M = ["MorphEvalHeb", "Jev"]
lines = []


def out(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    lines.append(s)


s = pd.read_csv(os.path.join(EVAL, "scores.csv"))
r = pd.read_csv(os.path.join(HERE, "jev_full_raw_data.csv"))
assert (r.row_id.values == np.arange(len(r))).all() and np.allclose(r.jev_noul_score, s.Jev)
out(f"raw data matches scores.csv Jev column: {len(s)} rows, 0 missing, cost ${r.jev_cost_usd.sum():.2f}")
s["plen"] = r.premise_len_chars.values
s["grp"] = np.where(s.doc_id.notna(), s.doc_id.astype(str), "u" + s.uid.astype(str))


def aucs(g):
    return "  ".join(f"{m}={roc_auc_score(g.y, g[m]):.3f}" for m in M)


out("\n## AUC")
out(f"all (n={len(s)}): {aucs(s)}")
for p, g in s.groupby("part"):
    out(f"{p} (n={len(g)}): {aucs(g)}")
for src, g in s[s.part == "MAFAT-Aug"].groupby("source"):
    out(f"  MAFAT-Aug/{src} (n={len(g)}): {aucs(g)}")
for p, g in s.groupby("part"):
    q = pd.qcut(g.plen, 4, labels=["Q1 short", "Q2", "Q3", "Q4 long"])
    for k, gg in g.groupby(q, observed=True):
        out(f"  {p} article length {k} (<= {gg.plen.max()} chars): {aucs(gg)}")

out("\n## Paired bootstrap, AUC(MorphEvalHeb) - AUC(Jev), 1000 resamples")
rng = np.random.default_rng(0)
for name, g in [("all", s)] + list(s.groupby("part")):
    ug, inv = np.unique(g.grp.values, return_inverse=True)
    idx = [np.where(inv == k)[0] for k in range(len(ug))]
    d = []
    for _ in range(1000):
        i = np.concatenate([idx[k] for k in rng.integers(0, len(ug), len(ug))])
        d.append(roc_auc_score(g.y.values[i], g.MorphEvalHeb.values[i]) - roc_auc_score(g.y.values[i], g.Jev.values[i]))
    d = np.array(d)
    out(f"{name}: diff={d.mean():.4f} 95% CI [{np.percentile(d, 2.5):.4f}, {np.percentile(d, 97.5):.4f}] "
        f"one-sided p={(d <= 0).mean():.3f} (uncorrected)")

out("\n## Detection of corrupted summaries at 5% false alarms (threshold = 5th pct of faithful scores)")
f = s[s.y == 1]
thr = {m: np.quantile(f[m], .05) for m in M}
e = s[s.y == 0].copy()
for m in M:
    e[m] = e[m] < thr[m]
for p, g in e.groupby("part"):
    out(f"{p} (n={len(g)}): " + "  ".join(f"{m}={g[m].mean():.3f}" for m in M))
rows = [(t.strip(), a, b) for ts, a, b in zip(e.error_types, e.MorphEvalHeb, e.Jev) if isinstance(ts, str)
        for t in ts.strip("[]").replace("'", "").replace('"', "").split(",") if t.strip()]
fam = pd.DataFrame(rows, columns=["error_type", "MorphEvalHeb", "Jev"]).groupby("error_type").agg(
    n=("Jev", "size"), MorphEvalHeb=("MorphEvalHeb", "mean"), Jev=("Jev", "mean"))
fam["gap"] = fam.MorphEvalHeb - fam.Jev
fam = fam.sort_values("Jev")
fam.round(3).to_csv(os.path.join(HERE, "jev_by_error_type.csv"))
out("per error type (MAFAT-Aug; a summary has several types, so rows overlap):")
out(fam.round(2).to_string())

out("\n## Faithful summaries Jev rejects (score < 0.5)")
for p, g in f.groupby("part"):
    out(f"{p}: {(g.Jev < .5).mean():.3f} of {len(g)}")

open(os.path.join(HERE, "jev_analysis.txt"), "w").write("\n".join(lines) + "\n")
