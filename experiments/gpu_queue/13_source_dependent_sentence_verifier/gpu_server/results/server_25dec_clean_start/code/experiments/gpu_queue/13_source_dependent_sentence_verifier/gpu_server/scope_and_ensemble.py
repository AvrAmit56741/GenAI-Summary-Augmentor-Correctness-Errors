"""Real pairs by kind of error, and model combinations. Usage (in the data folder): scope_and_ensemble.py <outputs dir> <real_pair_reading.json> [name=<scores csv> ...]
The kinds come from real_pair_reading.json: a reading of the 88 real errors made on 24 Dec 2026 from the sentences, the edit and
the evidence, before these runs and without model scores. It is ONE reading and nobody else has checked it, so the table is an
analysis of where the signal is, not a test set. Kinds: clear factual error; language-form error of a declared family;
typo or garbled text; every other error (weak or arguable). "Covered": a corrected word stands in the retrieved evidence.
For every arm: AUC between corrected and erroneous sentences on each subset, mean over runs, with a 95% interval from
resampling articles. Then rank-averaged combinations of arms (and of extra score files, e.g. a zero-shot LLM)."""
import sys, os, re, glob, json, numpy as np, pandas as pd
rankdata = lambda v: pd.Series(v).rank().values      # average ranks, without scipy
ROOT, READING = sys.argv[1], sys.argv[2]; EXTRA = dict(a.split("=", 1) for a in sys.argv[3:])
p = pd.read_csv("evq_real_pairs.csv"); R = json.load(open(READING)); W = lambda t: re.findall(r"\w+", str(t))
K = lambda k: p.fid.isin(set(R[k])).values
fact, form, typo = K("clear_factual"), K("language_form_in_declared_family"), K("typo_or_garbled"); assert not (fact & (form | typo)).any()
cov = np.array([any(x in e for x in W(a) if x not in W(b)) for a, b, e in zip(p.s_plus, p.s_minus, p.E)])
SUB = [("all", np.ones(len(p), bool)), ("clear factual", fact), ("clear factual, covered", fact & cov), ("language form, declared family", form), ("typo or garbled", typo), ("other (weak or arguable)", ~(fact | form | typo))]
arts = p.doc_id.values; U = np.unique(arts); idx = {a: np.where(arts == a)[0] for a in U}; rng = np.random.default_rng(0)
BOOT = [np.concatenate([idx[a] for a in rng.choice(U, len(U))]) for _ in range(1000)]
def auc(c, e): c, e = np.asarray(c), np.asarray(e); return float(((c[:, None] > e[None]) + .5 * (c[:, None] == e[None])).mean()) if len(c) else float("nan")
last = lambda d: sorted(glob.glob(f"{d}/real_scores_step*.csv"), key=lambda x: int(re.search(r"step(\d+)", x).group(1)))
ARMS = {}
for d in sorted(glob.glob(f"{ROOT}/*_seed*")):
    f = last(d)
    if not os.path.exists(f"{d}/done") or not f: continue
    x = pd.read_csv(f[-1])
    if len(x) == len(p) and (x.fid.astype(str).values == p.fid.astype(str).values).all(): ARMS.setdefault(re.sub(r"_seed\d+$", "", os.path.basename(d)), []).append((x.cor.values, x.err.values))
for name, f in EXTRA.items():
    x = pd.read_csv(f); assert (x.fid.astype(str).values == p.fid.astype(str).values).all(), name; ARMS[name] = [(x.cor.values, x.err.values)]
def row(name, runs):
    out = [f"{name} ({len(runs)})"]
    for _, m in SUB:
        v = np.mean([auc(c[m], e[m]) for c, e in runs]); b = [np.mean([auc(c[i][m[i]], e[i][m[i]]) for c, e in runs]) for i in BOOT]
        out.append(f"{v:.2f} [{np.nanpercentile(b, 2.5):.2f}, {np.nanpercentile(b, 97.5):.2f}]")
    print("| " + " | ".join(out) + " |")
print("AUC between the corrected and the erroneous sentences of the real pairs, by subset. " + ", ".join(f"{n}: {int(m.sum())} pairs" for n, m in SUB) + ".\n")
print("| Arm (runs) | " + " | ".join(n for n, _ in SUB) + " |"); print("|---|" + "---|" * len(SUB))
for a, runs in ARMS.items(): row(a, runs)
def combo(keys):      # mean of the rank-normalised scores: one averaged model per arm first
    z = []
    for k in keys: v = np.mean([np.r_[c, e] for c, e in ARMS[k]], 0); z.append(rankdata(v) / len(v))
    z = np.mean(z, 0); return [(z[:len(p)], z[len(p):])]
print("\nCombinations (rank-averaged scores).\n\n| Combination | " + " | ".join(n for n, _ in SUB) + " |"); print("|---|" + "---|" * len(SUB))
names = list(ARMS)
for a in [k for k in ("nli_start", "clean_cj", "four_row") if k in ARMS]:
    for b in [k for k in names if k not in ("nli_start", "clean_cj", "four_row", "two_row") and not k.startswith(("fam", "nli_fam", "two_row", "no_", "evidence", "real_"))] + [k for k in ("nli_start", "clean_cj") if k in ARMS and k != a]:
        if a < b or b in EXTRA: row(f"{a} + {b}", combo([a, b]))
