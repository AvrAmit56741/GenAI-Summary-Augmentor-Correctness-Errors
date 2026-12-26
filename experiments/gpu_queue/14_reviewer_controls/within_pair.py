"""Within-pair analysis of the real pairs: how the score of one sentence changes when its error is corrected.
Usage (in the data folder): within_pair.py REFERENCE name=<spec> ...   where <spec> is a glob of run folders (seeds are averaged per pair
after the per-seed statistics) or a csv with columns cor, err in the order first 92 pairs then new 87 pairs.
For each system: share of pairs with the erroneous version scored lower (D>0), by more than 0.05 and 0.10, mean and median D, share scored
confidently the wrong way (D<-0.05), AUC; and for every system the paired difference from REFERENCE with an article-clustered bootstrap.
Also the split by a fixed rule that uses no model output: pairs whose corrected words stand verbatim in the retrieved evidence."""
import sys, re, glob, difflib, numpy as np, pandas as pd
old = pd.read_csv("evq_real_pairs.csv"); new = pd.read_csv("real_new_test.csv")
P = pd.DataFrame(dict(doc=list(old.doc_id.astype(str)) + list(new.doc_id.astype(str)), E=list(old.E) + list(new.E), sp=list(old.s_plus) + list(new.s_plus), sm=list(old.s_minus) + list(new.s_minus)))
W = lambda t: re.findall(r"\w+", str(t))
def covered(sp, sm, E):      # every corrected span stands in the evidence of the corrected sentence
    a, b = W(sp), W(sm); sp_ = [" ".join(a[i1:i2]) for t, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if t != "equal" and i2 > i1]
    return bool(sp_) and all(re.search(rf"(?<!\w){re.escape(x)}(?!\w)", str(E)) for x in sp_)
P["covered"] = [covered(a, b, e) for a, b, e in zip(P.sp, P.sm, P.E)]
def load(spec):
    if spec.endswith(".csv"): d = pd.read_csv(spec); return [(d.cor.values.astype(float), d.err.values.astype(float))]
    out = []
    for f in sorted(glob.glob(spec)):
        a = sorted(glob.glob(f + "/real_scores_step*.csv"), key=lambda x: int(re.findall(r"step(\d+)", x)[-1])); b = sorted(glob.glob(f + "/real_new_step*.csv"), key=lambda x: int(re.findall(r"step(\d+)", x)[-1]))
        if a and b: x, y = pd.read_csv(a[-1]), pd.read_csv(b[-1]); out.append((np.r_[x.cor.values, y.cor.values], np.r_[x.err.values, y.err.values]))
    return out
auc = lambda c, e: float(((c[:, None] > e[None]) + .5 * (c[:, None] == e[None])).mean())
def stats(runs, idx):      # mean over seeds of each statistic on the pairs idx
    f = lambda c, e: np.array([(c - e > 0).mean() + .5 * (c == e).mean(), (c - e > .05).mean(), (c - e > .10).mean(), (c - e).mean(), np.median(c - e), (c - e < -.05).mean(), auc(c, e)])
    return np.mean([f(c[idx], e[idx]) for c, e in runs], 0)
ref, specs = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]); R = {k: load(v) for k, v in specs.items()}; R = {k: v for k, v in R.items() if v and len(v[0][0]) == len(P)}
docs = sorted(set(P.doc)); di = {d: np.where(P.doc.values == d)[0] for d in docs}; rng = np.random.default_rng(0); B = [np.concatenate([di[d] for d in rng.choice(docs, len(docs))]) for _ in range(2000)]
allp = np.arange(len(P)); bs = {k: np.array([stats(v, i) for i in B]) for k, v in R.items()}
ci = lambda x: f"[{np.percentile(x, 2.5):+.2f}, {np.percentile(x, 97.5):+.2f}]"
print(f"Real pairs {len(P)}, articles {len(docs)}; corrected words verbatim in the evidence: {int(P.covered.sum())} pairs. D = score(corrected) - score(erroneous). Bootstrap over articles, 2,000 draws.\n")
print("| System | runs | D>0 | D>0.05 | D>0.10 | mean D | median D | D<-0.05 | AUC |\n|---|---|---|---|---|---|---|---|---|")
for k, v in R.items(): s = stats(v, allp); print(f"| {k} | {len(v)} | {100 * s[0]:.0f}% | {100 * s[1]:.0f}% | {100 * s[2]:.0f}% | {s[3]:.3f} | {s[4]:.3f} | {100 * s[5]:.0f}% | {s[6]:.3f} |")
print(f"\nDifference from {ref} ({ref} minus the system), with 95% intervals:\n\n| System | D>0 | D>0.05 | D>0.10 | mean D | D<-0.05 | AUC |\n|---|---|---|---|---|---|---|")
for k in R:
    if k == ref: continue
    d = bs[ref] - bs[k]; p = stats(R[ref], allp) - stats(R[k], allp)
    print(f"| {k} | " + " | ".join(f"{(100 if j in (0, 1, 2, 5) else 1) * p[j]:+.{0 if j in (0, 1, 2, 5) else 3}f} " + (f"[{100 * np.percentile(d[:, j], 2.5):+.0f}, {100 * np.percentile(d[:, j], 97.5):+.0f}]" if j in (0, 1, 2, 5) else ci(d[:, j])) for j in (0, 1, 2, 3, 5, 6)) + " |")
print("\nBy the evidence rule (no model output is used to split):\n\n| System | covered: AUC | covered: D>0 | covered: D>0.05 | not covered: AUC | not covered: D>0 | not covered: D>0.05 |\n|---|---|---|---|---|---|---|")
cv, nc = np.where(P.covered.values)[0], np.where(~P.covered.values)[0]
for k, v in R.items(): a, b = stats(v, cv), stats(v, nc); print(f"| {k} | {a[6]:.3f} | {100 * a[0]:.0f}% | {100 * a[1]:.0f}% | {b[6]:.3f} | {100 * b[0]:.0f}% | {100 * b[1]:.0f}% |")
