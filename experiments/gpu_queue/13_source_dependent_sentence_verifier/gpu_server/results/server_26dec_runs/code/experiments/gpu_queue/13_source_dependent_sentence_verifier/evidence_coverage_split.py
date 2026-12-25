"""Real pairs split by whether the retrieved evidence holds the corrected words. Reproducible replacement of an earlier inline analysis.
Usage: evidence_coverage_split.py <evq_real_pairs.csv> name=<real_scores csv>[,<csv>...] ...
Corrected words: the words of the corrected sentence that are not in the erroneous one. Covered: at least one of them occurs in the
evidence retrieved for the corrected sentence ("all": every one of them). Gap: erroneous minus corrected sentences flagged at 0.5, in points."""
import sys, re, numpy as np, pandas as pd
e = pd.read_csv(sys.argv[1]); words = lambda t: re.findall(r"\w+", str(t))
w = [[x for x in words(r.s_plus) if x not in words(r.s_minus)] for r in e.itertuples()]
e["any"] = [bool(x) and any(y in str(E) for y in x) for x, E in zip(w, e.E)]; e["all"] = [bool(x) and all(y in str(E) for y in x) for x, E in zip(w, e.E)]
gap = lambda x: 100 * ((x.err < .5).mean() - (x.cor < .5).mean()) if len(x) else float("nan")
print(f"{len(e)} sentence pairs. Covered (at least one corrected word in the evidence): {100 * e['any'].mean():.0f}%; all corrected words: {100 * e['all'].mean():.0f}%\n")
print("| Scores | Covered: pairs | gap | Not covered: pairs | gap | All words covered: gap | Not all: gap |\n|---|---|---|---|---|---|---|")
rng = np.random.default_rng(0)
for spec in sys.argv[2:]:
    name, files = spec.split("=", 1); x = pd.concat([pd.read_csv(f) for f in files.split(",")]).merge(e[["fid", "s_plus", "any", "all"]].drop_duplicates("fid"), on="fid")
    def ci(m):
        d = x[m]; b = [gap(d.sample(len(d), replace=True, random_state=int(rng.integers(1e9)))) for _ in range(2000)]; return f"{gap(d):.0f} [{np.quantile(b, .025):.0f}, {np.quantile(b, .975):.0f}]"
    print(f"| {name} | {int(x['any'].sum())} | {ci(x['any'])} | {int((~x['any']).sum())} | {ci(~x['any'])} | {ci(x['all'])} | {ci(~x['all'])} |")
