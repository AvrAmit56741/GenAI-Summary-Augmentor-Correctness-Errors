"""Summary-only baseline: logistic regression on TF-IDF word (1-2) and character (2-5) n-grams of the summary.
No article and no encoder. Trained on the verifier's training pairs after removing every benchmark article.
    ~/.cache/morphevalheb_env/bin/python exp_summary_only_ngram.py   -> summary_only_ngram.txt
"""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import roc_auc_score
tr = pd.read_csv(os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets", "1_binary_verifier_RELEASED_041225", "train.csv"))
b = R.load_bench(); bi = b[b.part == "MAFAT-Aug"]; bn = b[b.part != "MAFAT-Aug"]
tr = tr[~tr.premise.astype(str).isin(set(b.premise))]
vec = make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                 TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000))
m = make_pipeline(vec, LogisticRegression(C=10, max_iter=2000)); m.fit(tr.hypothesis.astype(str), (tr.label == "entailment").astype(int))
def ci(y, p, g, B=500):
    rng = np.random.default_rng(0); ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}; out = []
    for _ in range(B):
        ii = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if len(set(y[ii])) > 1: out.append(roc_auc_score(y[ii], p[ii]))
    return np.percentile(out, [2.5, 97.5]).round(3).tolist()
lines = [f"training rows {len(tr)} (benchmark articles removed)"]
for name, d in [("Injected", bi), ("Natural", bn)]:
    p = m.predict_proba(d.hypothesis)[:, 1]; lines.append(f"{name}: AUC {roc_auc_score(d.y, p):.3f} {ci(d.y.values, p, d.premise.values)}")
neg = bi[bi.y == 0]; pos = bi[bi.y == 1]; et = neg.error_types.astype(str); pp = m.predict_proba(pos.hypothesis)[:, 1]
nf = et.apply(lambda s: len([x for x in s.split(",") if x.strip()]))
for name, k in [("no number edit and no negation", ~et.str.contains("number_swap") & ~et.str.contains("sentence_negation")), ("one family", nf == 1), ("2-3 families", (nf >= 2) & (nf <= 3)), ("10+ families", nf >= 10)]:
    s = neg[k]; lines.append(f"Injected negatives, {name} (n={len(s)}): AUC {roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(s))], np.r_[pp, m.predict_proba(s.hypothesis)[:, 1]]):.3f}")
open(os.path.join(HERE, "summary_only_ngram.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
