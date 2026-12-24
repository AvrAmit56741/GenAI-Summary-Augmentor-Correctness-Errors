"""Out-of-fold evaluation of experiment 9 (training on real LLM errors with their corrections).

    OUT_ROOT=<models> RESULTS_DIR=<tables> python evaluate_real_cv.py

Every real pair and every real erroneous summary is scored by a model that never saw its article:
arms RPI and RP have one model per fold (verifier_<arm>_fold<k>_seed<s>), which scores the articles of fold k only;
INJ (verifier_INJ_foldall_seed<s>) and the released verifier saw no real pair, so one model scores all folds.
An arm is reported only when all five folds of a seed are present (REQUIRE_ALL_FOLDS=0 reports partial arms, marked).
Scores are cached in RESULTS_DIR/scores_<model folder>.jsonl. Token limit: EVAL_MAXLEN (default 4096).

Also used by experiments 10, 11 and 12:
  SCORER=sentmin      every summary is split into sentences, each sentence is scored against the article, and the
                      summary's score is the lowest sentence score (default SCORER=summary: the whole summary at once)
  EXTRA_MODELS="name=path_or_hub_id:index,..."   further classifiers scored as they are, with no training on these
                      data (index = position of the "entailment / faithful" class). Used for the baselines.
                      "name=path:index:noarticle" scores a summary-only model: every article is replaced by "-".
  A model folder that holds llm_verifier.json is scored as a causal LLM (experiment 12).
  HELD_N (50): held-out injected pairs per number of errors, scored as a check that the injected skill is kept.
  TITLE: first line of the table.
  REAL_LIMIT=n: rehearsals only, n real summaries per fold. NO_RELEASED=1 leaves the released verifier out.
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
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from sentences import changed_pairs, scored_sentences
SCORER = os.environ.get("SCORER", "summary"); assert SCORER in ("summary", "sentmin"); SUF = "" if SCORER == "summary" else "_" + SCORER
EXTRA = {}; NOART = set(); PLACEHOLDER = "-"           # name -> (path, index of the faithful class); NOART: models that never see the article
for spec in filter(None, os.environ.get("EXTRA_MODELS", "").split(",")):
    name, rest = spec.split("=", 1); path, idx, *flag = rest.split(":"); EXTRA[name.strip()] = (path.strip(), int(idx))
    if flag == ["noarticle"]: NOART.add(name.strip())
pairs = pd.read_csv(os.environ.get("REAL_PAIRS") or os.path.join(D8, "real_pairs.csv")); folds = pd.read_csv(os.path.join(os.path.dirname(os.environ.get("REAL_PAIRS") or os.path.join(D8, "x")), "real_folds.csv"))
real = pd.read_csv(os.path.join(EV, "real_error_summaries.csv")); real["doc_id"] = real.doc_id.astype(str); folds["doc_id"] = folds.doc_id.astype(str)
real = real.merge(folds, on="doc_id", how="left"); assert real.fold.notna().all() and len(real) == 333
if os.environ.get("REAL_LIMIT"): real = real.groupby("fold").head(int(os.environ["REAL_LIMIT"]))      # rehearsals only
cwd = os.getcwd(); os.chdir(EV); sys.path.insert(0, EV)
import run_eval as R
bench = R.load_bench(); os.chdir(cwd)
inj = bench[bench.part == "MAFAT-Aug"]; fa = inj[inj.y == 1]; rs = np.random.RandomState(0)
sanity = pd.concat([fa, inj[inj.y == 0].sample(400, random_state=0), bench[(bench.part != "MAFAT-Aug") & (bench.y == 1)].sample(200, random_state=0), bench[(bench.part != "MAFAT-Aug") & (bench.y == 0)].sample(200, random_state=0)])
if os.environ.get("SANITY_N"): sanity = pd.concat([g.sample(min(len(g), int(os.environ["SANITY_N"])), random_state=0) for _, g in sanity.groupby(["part", "y"])])
# the changed sentence of each real pair: (corrected sentence, erroneous sentence); pairs whose two summaries do not align are left out
SENT = {x.finding_id: (changed_pairs(x.original_hypothesis, x.hypothesis) or [None])[0] for x in pairs.itertuples()}
SENT = {k: v for k, v in SENT.items() if v}
# held-out injected pairs (dataset 6), HELD_N per number of errors; skipped when the file is not built
_hf = os.path.join(REPO, "thesisdatasets", "finetune_datasets", "6_verifier_retrain_balanced_errors", "eval_balanced_heldout.csv"); HELD = []
if os.path.exists(_hf) and int(os.environ.get("HELD_N", 50)) > 0:
    _h = pd.read_csv(_hf); _h = _h[_h.neg_type.isin(["k1", "k2", "k3", "k4"]) & _h.original_hypothesis.notna()]
    _h = pd.concat([g.sample(min(len(g), int(os.environ.get("HELD_N", 50))), random_state=0) for _, g in _h.groupby("neg_type")])
    HELD = [(i, r.premise, r.original_hypothesis, r.hypothesis) for i, r in zip(_h.index, _h.itertuples())]
def jobs(fold):
    """(key, article, summary) to score for one fold; fold None = all folds."""
    p = pairs if fold is None else pairs[pairs.fold == fold]; r = real if fold is None else real[real.fold == fold]; J = []
    for x in p.itertuples():
        J += [(f"pair|{x.finding_id}|err", x.premise, x.hypothesis), (f"pair|{x.finding_id}|cor", x.premise, x.original_hypothesis),
              (f"pair|{x.finding_id}|err_noart", "", x.hypothesis), (f"pair|{x.finding_id}|cor_noart", "", x.original_hypothesis)]
    J += [(f"real|{i}", x.premise, x.summary) for i, x in zip(r.index, r.itertuples())]
    J += [(f"bench|{x.uid}", x.premise, x.hypothesis) for x in sanity.itertuples()]
    for x in p.itertuples():
        if x.finding_id in SENT: J += [(f"sent|{x.finding_id}|cor", x.premise, SENT[x.finding_id][0]), (f"sent|{x.finding_id}|err", x.premise, SENT[x.finding_id][1])]
    for i, a, o, c in HELD: J += [(f"held|{i}|orig", a, o), (f"held|{i}|copy", a, c)]
    return J
def load_scorer(path, idx=1):
    """f(article, text) -> P(faithful) for an encoder classifier or, when the folder holds llm_verifier.json, a causal LLM."""
    if os.path.exists(os.path.join(path, "llm_verifier.json")):
        from llm_verifier import load_scorer as L
        return L(path, R.device(), int(os.environ["LLM_EVAL_MAXLEN"]) if os.environ.get("LLM_EVAL_MAXLEN") else None)
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
    def f(a, s):
        try: enc = tok(str(a), str(s), return_tensors="pt", truncation="only_first", max_length=MAXLEN)
        except Exception: enc = tok(str(a), str(s), return_tensors="pt", truncation="longest_first", max_length=MAXLEN)   # the summary alone is longer than the limit
        with torch.no_grad(): return float(torch.softmax(model(**enc.to(R.device())).logits.float(), -1)[0, idx])
    return f
def score(path, name, J, idx=1):
    f = os.path.join(RES, f"scores_{name}{SUF}.jsonl"); done = {}
    if os.path.exists(f): done = {j["k"]: j["p"] for j in map(json.loads, open(f))}
    todo = [j for j in J if j[0] not in done]
    if todo:
        one = load_scorer(path, idx)
        if name in NOART: one = (lambda g: lambda a, s: g(PLACEHOLDER, s))(one)      # a summary-only model: the article is replaced by the placeholder it was trained with
        with open(f, "a") as fh:
            for n, (k, a, s) in enumerate(sorted(todo, key=lambda j: len(j[1]) + len(j[2]))):
                # a single sentence (keys sent|...) is always scored as it is; with SCORER=sentmin a summary gets its lowest sentence score
                done[k] = one(a, s) if SCORER == "summary" or k.startswith("sent|") else min(one(a, x) for x in scored_sentences(s))
                assert np.isfinite(done[k]), f"{name} returned a score that is not a number: check the transformers version (the NeoDictaBERT models were tested with 4.53; under 5.27 they returned NaN)"
                fh.write(json.dumps(dict(k=k, p=done[k])) + "\n"); fh.flush()
                if R.device() == "mps": torch.mps.empty_cache()
                if n % 200 == 0: print(name, n, "/", len(todo), flush=True)
        del one
    return done
# ---- which models
arms = {"released": {None: RELEASED}} if os.environ.get("NO_RELEASED") != "1" else {}
for name, (path, _) in EXTRA.items(): arms[name] = {None: path}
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
        S = score(path, arm if arm == "released" or arm in EXTRA else os.path.basename(path.rstrip("/")), jobs(fold), EXTRA[arm][1] if arm in EXTRA else 1)
        fa_p = np.array([S[f"bench|{u}"] for u in sanity[(sanity.part == "MAFAT-Aug") & (sanity.y == 1)].uid]); thr = {q: float(np.quantile(fa_p, q)) for q in (0.01, 0.05, 0.10)}
        bi = sanity[sanity.part == "MAFAT-Aug"]; bn = sanity[sanity.part != "MAFAT-Aug"]; g = lambda d, y: [S[f"bench|{u}"] for u in d[d.y == y].uid]
        for x in (pairs if fold is None else pairs[pairs.fold == fold]).itertuples():
            P.append(dict(fid=x.finding_id, doc=x.doc_id, clean=bool(x.clean_original), family=x.family, err=S[f"pair|{x.finding_id}|err"], cor=S[f"pair|{x.finding_id}|cor"],
                          serr=S.get(f"sent|{x.finding_id}|err", np.nan), scor=S.get(f"sent|{x.finding_id}|cor", np.nan),
                          err0=S[f"pair|{x.finding_id}|err_noart"], cor0=S[f"pair|{x.finding_id}|cor_noart"], **{f"t{int(q * 100)}": t for q, t in thr.items()}))
        for i, x in zip((real if fold is None else real[real.fold == fold]).index, (real if fold is None else real[real.fold == fold]).itertuples()):
            RL.append(dict(doc=x.doc_id, group=x.group, p=S[f"real|{i}"], **{f"t{int(q * 100)}": t for q, t in thr.items()}))
        ho = np.array([S[f"held|{i}|orig"] for i, *_ in HELD]); hc = np.array([S[f"held|{i}|copy"] for i, *_ in HELD])
        rows.append(dict(arm=arm, fold="all" if fold is None else fold, kind="sanity", faithful_injected_flagged=float((fa_p < 0.5).mean()), auc_injected=auc(g(bi, 1), g(bi, 0)), auc_natural=auc(g(bn, 1), g(bn, 0)),
                         held_pairs_lower=float((ho - hc > 0.05).mean()) if len(HELD) else float("nan")))
    P, RL = pd.DataFrame(P), pd.DataFrame(RL); per_pair[arm] = P
    def boot(d, fn):
        docs = d.doc.unique(); ix = {k: np.where(d.doc.values == k)[0] for k in docs}; rs = np.random.RandomState(0); v = []
        for _ in range(NBOOT): v.append(fn(d.iloc[np.concatenate([ix[k] for k in rs.choice(docs, len(docs))])]))
        return f"[{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]"
    M = {"pairs: erroneous scored below its correction by more than 0.05": (P, lambda d: float((d.cor - d.err > 0.05).mean())),
         "pairs: erroneous scored below its correction (any margin)": (P, lambda d: float((d.cor > d.err).mean())),
         "pairs: the same with NO article (should stay near the released value)": (P, lambda d: float((d.cor0 - d.err0 > 0.05).mean())),
         "pairs: erroneous flagged at 0.5": (P, lambda d: float((d.err < 0.5).mean())),
         "changed sentence alone: erroneous sentence scored below the corrected one by more than 0.05": (P[P.serr.notna()], lambda d: float((d.scor - d.serr > 0.05).mean())),
         "changed sentence alone: erroneous sentence flagged at 0.5": (P[P.serr.notna()], lambda d: float((d.serr < 0.5).mean())),
         "changed sentence alone: corrected sentence flagged at 0.5": (P[P.serr.notna()], lambda d: float((d.scor < 0.5).mean())),
         "pairs: correction flagged at 0.5, summaries with no other recorded error": (P[P.clean], lambda d: float((d.cor < 0.5).mean())),
         "pairs: correction flagged at the 5% threshold, summaries with no other recorded error": (P[P.clean], lambda d: float((d.cor < d.t5).mean())),
         "real erroneous summaries flagged at 0.5": (RL, lambda d: float((d.p < 0.5).mean())),
         "real erroneous summaries flagged at 1% false alarms on faithful Injected": (RL, lambda d: float((d.p < d.t1).mean())),
         "real erroneous summaries flagged at 5% false alarms": (RL, lambda d: float((d.p < d.t5).mean())),
         "real erroneous summaries flagged at 10% false alarms": (RL, lambda d: float((d.p < d.t10).mean())),
         "real erroneous summaries flagged at 5% false alarms, without the articles of the pairs": (RL[~RL.doc.isin(set(pairs.doc_id.astype(str)))], lambda d: float((d.p < d.t5).mean()))}
    for name, (d, fn) in M.items(): rows.append(dict(arm=arm, kind="result", measure=name, n=len(d), value=fn(d) if len(d) else float("nan"), ci=boot(d, fn) if len(d) > 1 else "", partial=partial))
res = pd.DataFrame(rows); res.to_csv(os.path.join(RES, f"real_cv_results{SUF}.csv"), index=False)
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
out = ["# " + os.environ.get("TITLE", "Experiment 9: training on real errors, out-of-fold results"), "",
       f"88 real pairs (erroneous LLM summary, the same summary with one sentence corrected) and the 333 real erroneous summaries. Token limit {MAXLEN}.",
       "Scoring: " + ("the whole summary at once." if SCORER == "summary" else "each sentence of the summary against the article; the summary's score is its lowest sentence score (sentences under four words are skipped)."),
       "Intervals: bootstrap over articles. Every item is scored by a model that did not see its article.",
       "The n column is the full count; a cell with its own (n=...) covers fewer items, because not all folds of that arm were found.", ""]
r = res[res.kind == "result"]; names = list(dict.fromkeys(r.arm))
if len(r):
    out += ["| Measure | n | " + " | ".join(n + (" (PARTIAL)" if r[r.arm == n].partial.any() else "") for n in names) + " |", "|---|---|" + "---|" * len(names)]
    for m in dict.fromkeys(r.measure):
        x = r[r.measure == m]; out.append(f"| {m} | {int(x.n.iloc[0])} | " + " | ".join((lambda y: (f"{y.value.iloc[0]:.3f} {y.ci.iloc[0]}" + (f" (n={int(y.n.iloc[0])})" if y.n.iloc[0] != x.n.iloc[0] else "")) if len(y) else "")(x[x.arm == n]) for n in names) + " |")
out += ["", f"Summary-only control (n-gram classifier, no article, trained on the other folds): correction ranked above the erroneous summary in {np.mean(ng):.3f} of {len(ng)} pairs (0.5 = chance).", "",
        "## Benchmark sanity per model (639 faithful Injected, 400 unfaithful Injected, 400 Natural)", "", f"| arm | fold | faithful Injected flagged | AUC Injected | AUC Natural | held-out injected pairs ({len(HELD)}): copy below its original by more than 0.05 |", "|---|---|---|---|---|---|"]
for x in res[res.kind == "sanity"].itertuples(): out.append(f"| {x.arm} | {x.fold} | {x.faithful_injected_flagged:.3f} | {x.auc_injected:.3f} | {x.auc_natural:.3f} | {x.held_pairs_lower:.3f} |")
if "released" in per_pair:
    out += ["", "## Paired difference from the released verifier (same pairs; bootstrap over articles)", "", "| arm | erroneous below its correction by more than 0.05: arm minus released | 95% interval |", "|---|---|---|"]
    b = per_pair["released"].set_index("fid")
    for n, P in per_pair.items():
        if n == "released" or len(P) != len(b): continue
        P = P.set_index("fid").loc[b.index]; dlt = ((P.cor - P.err > 0.05).astype(float) - (b.cor - b.err > 0.05).astype(float)).values; docs = b.doc.values; u = np.unique(docs); rs = np.random.RandomState(0)
        v = [np.mean(np.concatenate([dlt[docs == k] for k in rs.choice(u, len(u))])) for _ in range(NBOOT)]; out.append(f"| {n} | {dlt.mean():+.3f} | [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}] |")
open(os.path.join(RES, f"real_cv_summary{SUF}.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
