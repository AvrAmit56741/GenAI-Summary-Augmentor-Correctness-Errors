"""Summary-only n-gram classifier (exp_summary_only_ngram.py) on the 333 real erroneous summaries and the 209 faithful references.
    ~/.cache/morphevalheb_env/bin/python exp_ngram_real333.py -> ngram_real333.txt
"""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import roc_auc_score
tr = pd.read_csv(os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets", "1_binary_verifier_RELEASED_041225", "train.csv"))
b = R.load_bench(); real = pd.read_csv(os.path.join(HERE, "real_error_summaries.csv"))
tr = tr[~tr.premise.astype(str).isin(set(b.premise) | set(real.premise.astype(str)))]
vec = make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                 TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300000))
m = make_pipeline(vec, LogisticRegression(C=10, max_iter=2000)); m.fit(tr.hypothesis.astype(str), (tr.label == "entailment").astype(int))
ctrl = b[(b.part == "MAFAT-Aug") & (b.y == 1) & b.method.isna()]
pr = m.predict_proba(real.summary.astype(str))[:, 1]; pc = m.predict_proba(ctrl.hypothesis)[:, 1]
lines = [f"training rows {len(tr)}", f"real erroneous flagged (p<0.5): {100 * (pr < 0.5).mean():.1f}% of {len(pr)} (older {100 * (pr[real.group == 'older'] < 0.5).mean():.1f}%, newer {100 * (pr[real.group != 'older'] < 0.5).mean():.1f}%)",
         f"faithful references flagged: {100 * (pc < 0.5).mean():.1f}% of {len(pc)}",
         f"AUC, faithful references against real erroneous summaries: {roc_auc_score(np.r_[np.ones(len(pc)), np.zeros(len(pr))], np.r_[pc, pr]):.3f} (different articles and writers: reflects style as well as errors)"]
open(os.path.join(HERE, "ngram_real333.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
