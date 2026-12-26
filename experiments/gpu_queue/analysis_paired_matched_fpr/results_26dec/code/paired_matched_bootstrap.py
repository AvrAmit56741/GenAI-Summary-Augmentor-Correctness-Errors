"""Paired bootstrap: real erroneous summaries flagged at the SAME false-alarm rate, a retrained model minus the released verifier.

The threshold of each model is the q-quantile of its scores on the 639 faithful Injected summaries of the benchmark
(the definition used by exp_real_errors_matched_fpr.py and evaluate_real_cv.py). Each bootstrap replicate resamples
the 333 real erroneous summaries by article AND the 639 faithful summaries (so the threshold uncertainty is included),
recomputes every threshold, and takes the difference of flagged shares on the same items. Several seeds of one arm are
pooled by averaging their differences inside each replicate.

  python paired_matched_bootstrap.py matched <EV dir> <out.txt> <arm>=<tag1>,<tag2>,... [...]
       models scored by exp_real_errors_matched_fpr.py: EV/real_errors_matched_fpr_<tag>.csv + EV/retrain_bench_<tag>.jsonl
  python paired_matched_bootstrap.py exp9 <exp9 dir> <results dir> <out.txt> <arm prefix> ...
       out-of-fold models of experiment 9 (scores_*.jsonl of evaluate_real_cv.py; per-fold thresholds)
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
NB = int(os.environ.get("NBOOT", 2000)); QS = (0.01, 0.05, 0.10)
def run(models, ref, docs, out, title):
    """models: {arm: [model]}; model = (p_real[333], [(mask over real, fa_scores[639])...]); ref: released model."""
    u = np.unique(docs); ix = {d: np.where(docs == d)[0] for d in u}; nfa = len(ref[1][0][1]); rs = np.random.RandomState(0)
    def rate(m, ri, fi, q):
        p = m[0][ri]; f = np.zeros(len(ri), bool)
        for mask, fa in m[1]: f |= mask[ri] & (p < np.quantile(fa[fi], q))
        return f.mean()
    allr, allf = np.arange(len(docs)), np.arange(nfa)
    L = [title, f"real erroneous summaries: {len(docs)} ({len(u)} articles); faithful Injected: {nfa}; bootstrap replicates: {NB}", "",
         "| arm | seeds | false alarms | released | arm (mean over seeds) | difference | 95% interval | share of replicates with difference <= 0 |", "|---|---|---|---|---|---|---|---|"]
    B = [(np.concatenate([ix[d] for d in rs.choice(u, len(u))]), rs.randint(0, nfa, nfa)) for _ in range(NB)]
    for arm, ms in models.items():
        for q in QS:
            r0 = rate(ref, allr, allf, q); ra = np.mean([rate(m, allr, allf, q) for m in ms])
            d = np.array([np.mean([rate(m, ri, fi, q) for m in ms]) - rate(ref, ri, fi, q) for ri, fi in B])
            L.append(f"| {arm} | {len(ms)} | {int(q * 100)}% | {r0:.3f} | {ra:.3f} | {ra - r0:+.3f} | [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] | {(d <= 0).mean():.3f} |")
        for i, m in enumerate(ms if len(ms) > 1 else []):
            d = np.array([rate(m, ri, fi, .05) - rate(ref, ri, fi, .05) for ri, fi in B])
            L.append(f"| {arm} model {i + 1} alone | 1 | 5% | {rate(ref, allr, allf, .05):.3f} | {rate(m, allr, allf, .05):.3f} | {rate(m, allr, allf, .05) - rate(ref, allr, allf, .05):+.3f} | [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] | {(d <= 0).mean():.3f} |")
    open(out, "w").write("\n".join(L) + "\n"); print("\n".join(L))
if sys.argv[1] == "matched":
    EV, out = sys.argv[2], sys.argv[3]; os.chdir(EV); sys.path.insert(0, EV); import run_eval as R
    b = R.load_bench(); inj = ((b.part == "MAFAT-Aug") & (b.y == 1)).values
    rel_fa = pd.read_csv("scores.csv").set_index("uid").MorphEvalHeb.reindex(b.uid).values[inj]
    models, ref, docs = {}, None, None
    for spec in sys.argv[4:]:
        arm, tags = spec.split("="); models[arm] = []
        for t in tags.split(","):
            sc = pd.read_csv(f"real_errors_matched_fpr_{t}.csv"); fa = pd.read_json(f"retrain_bench_{t}.jsonl", lines=True).drop_duplicates("uid").set_index("uid").p.reindex(b.uid).values[inj]
            assert not np.isnan(fa).any() and len(sc) == 333
            if ref is None: ref = (sc.p_released.values, [(np.ones(333, bool), rel_fa)]); docs = sc.doc_id.astype(str).values
            assert np.allclose(sc.p_released.values, ref[0], atol=1e-4), f"{t}: released scores differ"   # same items in the same order
            models[arm].append((sc.p_new.values, [(np.ones(333, bool), fa)]))
    run(models, ref, docs, out, f"Paired matched-false-alarm bootstrap ({os.path.basename(out)})")
else:
    E9, RES, out = sys.argv[2], sys.argv[3], sys.argv[4]; os.environ["RESULTS_DIR"] = RES
    src = open(os.path.join(E9, "evaluate_real_cv.py")).read().split("# ---- which models")[0]; g = {"__file__": os.path.join(E9, "evaluate_real_cv.py")}; exec(compile(src, "evaluate_real_cv_head", "exec"), g)
    real, fa_uid = g["real"], g["sanity"][(g["sanity"].part == "MAFAT-Aug") & (g["sanity"].y == 1)].uid.tolist()
    load = lambda f: {j["k"]: j["p"] for j in map(json.loads, open(f))}
    def model(files):   # files: {fold or None: scores file}
        p = np.full(len(real), np.nan); th = []
        for fold, f in files.items():
            S = load(f); mask = np.ones(len(real), bool) if fold is None else (real.fold == fold).values
            p[mask] = [S[f"real|{i}"] for i in real.index[mask]]; th.append((mask, np.array([S[f"bench|{u}"] for u in fa_uid])))
        assert not np.isnan(p).any(); return (p, th)
    ref = model({None: os.path.join(RES, "scores_released.jsonl")}); models = {}
    for arm in sys.argv[5:]:
        seeds = sorted({re.search(r"_seed(\d+)\.jsonl$", f).group(1) for f in glob.glob(os.path.join(RES, f"scores_verifier_{arm}_fold*_seed*.jsonl"))})
        models[arm] = []
        for s in seeds:
            fs = {None if m.group(1) == "all" else int(m.group(1)): f for f in glob.glob(os.path.join(RES, f"scores_verifier_{arm}_fold*_seed{s}.jsonl")) for m in [re.search(r"_fold(all|\d)_seed", f)]}
            if None in fs or sorted(fs) == [0, 1, 2, 3, 4]: models[arm].append(model(fs))
    run(models, ref, real.doc_id.astype(str).values, out, f"Paired matched-false-alarm bootstrap, experiment 9 out-of-fold ({os.path.basename(out)})")
