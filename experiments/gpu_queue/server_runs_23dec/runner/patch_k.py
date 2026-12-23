import sys
p = sys.argv[1]; s = open(p, encoding="utf-8").read()
old = 'd = d[d.doc.isin(gold.doc)]; thr = float(np.quantile(gold.p, 0.05))'
new = ('if len(gold): d = d[d.doc.isin(gold.doc)]; thr = float(np.quantile(gold.p, 0.05))\n'
       'else: thr = float("nan"); print("no unedited reference scored >= 0.5: the 5%-false-alarm threshold is undefined, flagged_5fa = NaN", flush=True)')
old2 = 'f5, f50 = int((x.p < thr).sum()), int((x.p < 0.5).sum()); lo, hi = wil(f5, len(x))'
new2 = 'f5, f50 = int((x.p < thr).sum()), int((x.p < 0.5).sum()); lo, hi = wil(f5, len(x)) if thr == thr else (np.nan, np.nan)'
old3 = 'flagged_5fa=f5 / len(x), ci_lo'
new3 = 'flagged_5fa=f5 / len(x) if thr == thr else np.nan, ci_lo'
old4 = 'flagged_5fa=(q.p < thr).mean(), flagged_05'
new4 = 'flagged_5fa=(q.p < thr).mean() if thr == thr else np.nan, flagged_05'
if new in s: print("already patched", p); sys.exit()
for o, n in [(old, new), (old2, new2), (old3, new3), (old4, new4)]:
    assert s.count(o) == 1, (p, o); s = s.replace(o, n)
open(p, "w", encoding="utf-8").write(s); print("patched", p)
