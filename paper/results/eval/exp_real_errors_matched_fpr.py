"""Real erroneous summaries: released verifier against another verifier at the SAME false-alarm rate, and split by
whether the article was in the released verifier's training file.

A model that distrusts everything flags more real errors and more faithful summaries alike. So for each model the
threshold is set on the 209 faithful Hebrew reference summaries of the benchmark's Injected part (and, separately, on
all 639 faithful Injected summaries) to give 1%, 5% and 10% false alarms, and the real erroneous summaries are counted
at that threshold.

    python exp_real_errors_matched_fpr.py <model dir> <tag> <benchmark scores of that model: .npy in load_bench order, or retrain_bench_<run>.jsonl>
    -> real_errors_matched_fpr_<tag>.csv (per-summary scores), real_errors_matched_fpr_<tag>.txt
"""
import os, sys, numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
from transformers import AutoModelForSequenceClassification, AutoTokenizer
NEW, TAG, NPY = sys.argv[1], sys.argv[2], sys.argv[3]; OLD = os.path.join(R.MODELS, "NLI-hebrew-binary-correctness-metric")
OUT = os.path.join(HERE, f"real_errors_matched_fpr_{TAG}.csv"); real = pd.read_csv(os.path.join(HERE, "real_error_summaries.csv"))
def score(path):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True); m = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval(); out = []
    for a, s in zip(real.premise, real.summary):
        with torch.no_grad(): out.append(float(torch.softmax(m(**tok(str(a), str(s), return_tensors="pt", truncation="only_first", max_length=int(os.environ.get("EVAL_MAXLEN", 3072))).to(R.device())).logits.float(), -1)[0, 1]))
        if R.device() == "mps": torch.mps.empty_cache()
    return np.array(out)
if os.path.exists(OUT): sc = pd.read_csv(OUT)
else: sc = real[["group", "model", "doc_id"]].copy(); sc["p_released"] = score(OLD); sc["p_new"] = score(NEW)
_n = lambda x: " ".join(str(x).split())       # articles are matched after normalising whitespace (74 articles; 59 with exact text)
_rt = os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets", "1_binary_verifier_RELEASED_041225", "train.csv")
if os.path.exists(_rt): sc["article_in_released_training"] = real.premise.map(_n).isin(set(pd.read_csv(_rt, usecols=["premise"]).premise.map(_n))).values
sc.to_csv(OUT, index=False)
b = R.load_bench(); po = pd.read_csv(os.path.join(HERE, "scores.csv")).set_index("uid").MorphEvalHeb.reindex(b.uid).values; pn = np.load(NPY) if NPY.endswith(".npy") else pd.read_json(NPY, lines=True).drop_duplicates("uid").set_index("uid").p.reindex(b.uid).values   # .npy in load_bench order, or the .jsonl (uid, p) that exp_mfact_he.py writes
assert not np.isnan(pn).any(), "benchmark scores are incomplete"
inj = (b.part == "MAFAT-Aug").values & (b.y == 1).values; refs = inj & b.method.isna().values
L = [f"model: {TAG}; real erroneous summaries: {len(sc)}; faithful Injected summaries: {int(inj.sum())} (of them original references: {int(refs.sum())})", "",
     "At the fixed threshold 0.5:"]
def line(name, k): return f"  {name}: n={int(k.sum())}  released {100 * (sc.p_released[k] < .5).mean():.1f}%  new {100 * (sc.p_new[k] < .5).mean():.1f}%"
seen = sc.article_in_released_training.values; ALLK = np.ones(len(sc), bool)
for name, k in [("all", ALLK), ("older", (sc.group == "older").values), ("newer", (sc.group == "newer").values), ("article in the released training file", seen), ("article not in it", ~seen),
                ("not in it, older", ~seen & (sc.group == "older").values), ("not in it, newer", ~seen & (sc.group == "newer").values)]: L.append(line(name, k))
L.append(f"  faithful Injected flagged: released {100 * (po[inj] < .5).mean():.1f}%  new {100 * (pn[inj] < .5).mean():.1f}%; original references only: released {100 * (po[refs] < .5).mean():.1f}%  new {100 * (pn[refs] < .5).mean():.1f}%")
for cname, c in [("all faithful Injected summaries", inj), ("original reference summaries only", refs)]:
    L += ["", f"At the same false-alarm rate, threshold set on {cname}:"]
    for fpr in (0.01, 0.05, 0.10):
        to, tn = np.quantile(po[c], fpr), np.quantile(pn[c], fpr)
        for name, k in [("all", ALLK), ("article not in the released training file", ~seen)]:
            L.append(f"  false alarms {int(fpr * 100)}%, {name}: released {100 * (sc.p_released[k] < to).mean():.1f}%  new {100 * (sc.p_new[k] < tn).mean():.1f}%   (thresholds {to:.3f} / {tn:.3f})")
from sklearn.metrics import roc_auc_score
for cname, c in [("all faithful Injected summaries", inj), ("original references", refs)]:
    L.append(f"AUC, {cname} against the real erroneous summaries: released {roc_auc_score(np.r_[np.ones(c.sum()), np.zeros(len(sc))], np.r_[po[c], sc.p_released]):.3f}  new {roc_auc_score(np.r_[np.ones(c.sum()), np.zeros(len(sc))], np.r_[pn[c], sc.p_new]):.3f}   (different articles and writers; not a clean discrimination figure)")
open(os.path.join(HERE, f"real_errors_matched_fpr_{TAG}.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
