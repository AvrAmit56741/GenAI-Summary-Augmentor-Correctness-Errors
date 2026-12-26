"""Out-of-fold evaluation of experiment 9 (training on real LLM errors with their corrections).

    OUT_ROOT=<models> RESULTS_DIR=<tables> python evaluate_real_cv.py

Every real pair and every real erroneous summary is scored by a model that never saw its article:
arms RPI and RP have one model per fold (verifier_<arm>_fold<k>_seed<s>), which scores the articles of fold k only;
INJ (verifier_INJ_foldall_seed<s>) and the released verifier saw no real pair, so one model scores all folds.
An arm is reported only when all five folds of a seed are present (REQUIRE_ALL_FOLDS=0 reports partial arms, marked).
Scores are cached in RESULTS_DIR/scores_<model folder>.jsonl. Token limit: EVAL_MAXLEN (default 4096).
"""
import glob, hashlib, json, os, re, sys
import numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", "..", ".."); EV = os.path.join(REPO, "paper", "results", "eval")
OUT_ROOT = os.environ.get("OUT_ROOT", os.path.join(HERE, "outputs")); RES = os.environ.get("RESULTS_DIR", os.path.join(HERE, "results")); os.makedirs(RES, exist_ok=True)
D8 = os.path.join(REPO, "thesisdatasets", "finetune_datasets", "8_real_error_pairs")
MAXLEN = int(os.environ.get("EVAL_MAXLEN", 4096)); NBOOT = int(os.environ.get("NBOOT", 2000)); STRICT = os.environ.get("REQUIRE_ALL_FOLDS", "1") == "1"
RELEASED = os.environ.get("RELEASED", os.path.expanduser("~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric"))
norm = lambda x: " ".join(str(x).split()); md = lambda s: hashlib.md5(s.encode()).hexdigest()[:16]
pairs = pd.read_csv(os.environ.get("REAL_PAIRS") or os.path.join(D8, "real_pairs.csv")); folds = pd.read_csv(os.path.join(os.path.dirname(os.environ.get("REAL_PAIRS") or os.path.join(D8, "x")), "real_folds.csv"))
real = pd.read_csv(os.path.join(EV, "real_error_summaries.csv")); real["doc_id"] = real.doc_id.astype(str); folds["doc_id"] = folds.doc_id.astype(str)
real = real.merge(folds, on="doc_id", how="left"); assert real.fold.notna().all() and len(real) == 333
cwd = os.getcwd(); os.chdir(EV); sys.path.insert(0, EV)
import run_eval as R
bench = R.load_bench(); os.chdir(cwd)
inj = bench[bench.part == "MAFAT-Aug"]; fa = inj[inj.y == 1]; rs = np.random.RandomState(0)
sanity = pd.concat([fa, inj[inj.y == 0].sample(400, random_state=0), bench[(bench.part != "MAFAT-Aug") & (bench.y == 1)].sample(200, random_state=0), bench[(bench.part != "MAFAT-Aug") & (bench.y == 0)].sample(200, random_state=0)])
if os.environ.get("SANITY_N"): sanity = pd.concat([g.sample(min(len(g), int(os.environ["SANITY_N"])), random_state=0) for _, g in sanity.groupby(["part", "y"])])
def jobs(fold):
    """(key, article, summary) to score for one fold; fold None = all folds."""
    p = pairs if fold is None else pairs[pairs.fold == fold]; r = real if fold is None else real[real.fold == fold]; J = []
    for x in p.itertuples():
        J += [(f"pair|{x.finding_id}|err", x.premise, x.hypothesis), (f"pair|{x.finding_id}|cor", x.premise, x.original_hypothesis),
              (f"pair|{x.finding_id}|err_noart", "", x.hypothesis), (f"pair|{x.finding_id}|cor_noart", "", x.original_hypothesis)]
    J += [(f"real|{i}", x.premise, x.summary) for i, x in zip(r.index, r.itertuples())]
    J += [(f"bench|{x.uid}", x.premise, x.hypothesis) for x in sanity.itertuples()]
    return J
def score(path, name, J):
    f = os.path.join(RES, f"scores_{name}.jsonl"); done = {}
    if os.path.exists(f): done = {j["k"]: j["p"] for j in map(json.loads, open(f))}
    todo = [j for j in J if j[0] not in done]
    if todo:
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
        with open(f, "a") as fh:
            for n, (k, a, s) in enumerate(sorted(todo, key=lambda j: len(j[1]) + len(j[2]))):
                try: enc = tok(str(a), str(s), return_tensors="pt", truncation="only_first", max_length=MAXLEN)
                except Exception: enc = tok(str(a), str(s), return_tensors="pt", truncation="longest_first", max_length=MAXLEN)   # the summary alone is longer than the limit
                enc = enc.to(R.device())
                with torch.no_grad(): done[k] = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
                fh.write(json.dumps(dict(k=k, p=done[k])) + "\n"); fh.flush()
                if R.device() == "mps": torch.mps.empty_cache()
                if n % 200 == 0: print(name, n, "/", len(todo), flush=True)
        del model
    return done
# ---- which models
arms = {"released": {None: RELEASED}}
for d in sorted(glob.glob(os.path.join(OUT_ROOT, "verifier_*_fold*_seed*"))):
    m = re.match(r"verifier_(.+)_fold(all|\d)_seed(\d+)$", os.path.basename(d))
    if m and os.path.exists(os.path.join(d, "all_results.json")): arms.setdefault(f"{m.group(1)} seed {m.group(3)}", {})[None if m.group(2) == "all" else int(m.group(2))] = d
auc = lambda pos, neg: float((np.asarray(pos)[:, None] > np.asarray(neg)[None, :]).mean() + 0.5 * (np.asarray(pos)[:, None] == np.asarray(neg)[None, :]).mean()) if len(pos) and len(neg) else float("nan")
rows = []; per_pair = {}
for arm, models in arms.items():
    fl = sorted(k for k in models if k is not None); partial = bool(fl) and fl != [0, 1, 2, 3, 4]
    if partial and STRICT: print(f"skipping {arm}: folds {fl} of 5 are finished"); continue
    P, RL = [], []            # per pair, per real summary: scored by the model of its own fold
    for fold, path in models.items():
        S = score(path, os.path.basename(path.rstrip("/")) if fold is not None or arm != "released" else "released", jobs(fold))
        fa_p = np.array([S[f"bench|{u}"] for u in sanity[(sanity.part == "MAFAT-Aug") & (sanity.y == 1)].uid]); thr = {q: float(np.quantile(fa_p, q)) for q in (0.01, 0.05, 0.10)}
        bi = sanity[sanity.part == "MAFAT-Aug"]; bn = sanity[sanity.part != "MAFAT-Aug"]; g = lambda d, y: [S[f"bench|{u}"] for u in d[d.y == y].uid]
        for x in (pairs if fold is None else pairs[pairs.fold == fold]).itertuples():
            P.append(dict(fid=x.finding_id, doc=x.doc_id, clean=bool(x.clean_original), family=x.family, err=S[f"pair|{x.finding_id}|err"], cor=S[f"pair|{x.finding_id}|cor"],
                          err0=S[f"pair|{x.finding_id}|err_noart"], cor0=S[f"pair|{x.finding_id}|cor_noart"], **{f"t{int(q * 100)}": t for q, t in thr.items()}))
        for i, x in zip((real if fold is None else real[real.fold == fold]).index, (real if fold is None else real[real.fold == fold]).itertuples()):
            RL.append(dict(doc=x.doc_id, group=x.group, p=S[f"real|{i}"], **{f"t{int(q * 100)}": t for q, t in thr.items()}))
        rows.append(dict(arm=arm, fold="all" if fold is None else fold, kind="sanity", faithful_injected_flagged=float((fa_p < 0.5).mean()), auc_injected=auc(g(bi, 1), g(bi, 0)), auc_natural=auc(g(bn, 1), g(bn, 0))))
    P, RL = pd.DataFrame(P), pd.DataFrame(RL); per_pair[arm] = P
    def boot(d, fn):
        docs = d.doc.unique(); ix = {k: np.where(d.doc.values == k)[0] for k in docs}; rs = np.random.RandomState(0); v = []
        for _ in range(NBOOT): v.append(fn(d.iloc[np.concatenate([ix[k] for k in rs.choice(docs, len(docs))])]))
        return f"[{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]"
    M = {"pairs: erroneous scored below its correction by more than 0.05": (P, lambda d: float((d.cor - d.err > 0.05).mean())),
         "pairs: erroneous scored below its correction (any margin)": (P, lambda d: float((d.cor > d.err).mean())),
         "pairs: the same with NO article (should stay near the released value)": (P, lambda d: float((d.cor0 - d.err0 > 0.05).mean())),
         "pairs: erroneous flagged at 0.5": (P, lambda d: float((d.err < 0.5).mean())),
         "pairs: correction flagged at 0.5, summaries with no other recorded error": (P[P.clean], lambda d: float((d.cor < 0.5).mean())),
         "pairs: correction flagged at the 5% threshold, summaries with no other recorded error": (P[P.clean], lambda d: float((d.cor < d.t5).mean())),
         "real erroneous summaries flagged at 0.5": (RL, lambda d: float((d.p < 0.5).mean())),
         "real erroneous summaries flagged at 1% false alarms on faithful Injected": (RL, lambda d: float((d.p < d.t1).mean())),
         "real erroneous summaries flagged at 5% false alarms": (RL, lambda d: float((d.p < d.t5).mean())),
         "real erroneous summaries flagged at 10% false alarms": (RL, lambda d: float((d.p < d.t10).mean())),
         "real erroneous summaries flagged at 5% false alarms, without the articles of the pairs": (RL[~RL.doc.isin(set(pairs.doc_id.astype(str)))], lambda d: float((d.p < d.t5).mean()))}
    for name, (d, fn) in M.items(): rows.append(dict(arm=arm, kind="result", measure=name, n=len(d), value=fn(d) if len(d) else float("nan"), ci=boot(d, fn) if len(d) > 1 else "", partial=partial))
res = pd.DataFrame(rows); res.to_csv(os.path.join(RES, "real_cv_results.csv"), index=False)
# ---- summary-only control: an n-gram classifier trained on the training folds' pairs, tested on the held-out fold, no article
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
ng = []
for k in range(5):
    tr, te = pairs[pairs.fold != k], pairs[pairs.fold == k]
    m = make_pipeline(make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=200000)), LogisticRegression(C=10, max_iter=2000))
    m.fit(list(tr.hypothesis) + list(tr.original_hypothesis), [0] * len(tr) + [1] * len(tr)); ng += list(m.predict_proba(list(te.original_hypothesis))[:, 1] > m.predict_proba(list(te.hypothesis))[:, 1])
# ---- table
out = ["# Experiment 9: training on real errors, out-of-fold results", "",
       f"88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit {MAXLEN}.",
       "Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.", ""]
r = res[res.kind == "result"]; names = list(dict.fromkeys(r.arm))
if len(r):
    out += ["| Measure | n | " + " | ".join(n + (" (PARTIAL)" if r[r.arm == n].partial.any() else "") for n in names) + " |", "|---|---|" + "---|" * len(names)]
    for m in dict.fromkeys(r.measure):
        x = r[r.measure == m]; out.append(f"| {m} | {int(x.n.iloc[0])} | " + " | ".join((lambda y: f"{y.value.iloc[0]:.3f} {y.ci.iloc[0]}" if len(y) else "")(x[x.arm == n]) for n in names) + " |")
out += ["", f"Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in {np.mean(ng):.3f} of {len(ng)} pairs (0.5 = chance).", "",
        "## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)", "", "| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural |", "|---|---|---|---|---|"]
for x in res[res.kind == "sanity"].itertuples(): out.append(f"| {x.arm} | {x.fold} | {x.faithful_injected_flagged:.3f} | {x.auc_injected:.3f} | {x.auc_natural:.3f} |")
if "released" in per_pair:
    out += ["", "## Paired difference from the released verifier (same pairs; bootstrap over articles)", "", "| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |", "|---|---|---|"]
    b = per_pair["released"].set_index("fid")
    for n, P in per_pair.items():
        if n == "released" or len(P) != len(b): continue
        P = P.set_index("fid").loc[b.index]; dlt = ((P.cor - P.err > 0.05).astype(float) - (b.cor - b.err > 0.05).astype(float)).values; docs = b.doc.values; u = np.unique(docs); rs = np.random.RandomState(0)
        v = [np.mean(np.concatenate([dlt[docs == k] for k in rs.choice(u, len(u))])) for _ in range(NBOOT)]; out.append(f"| {n} | {dlt.mean():+.3f} | [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}] |")
open(os.path.join(RES, "real_cv_summary.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
