"""Paired bootstrap over the 92 real sentence pairs: Qwen3-8B four_row (3 seeds) against encoder arms (3 seeds each).
AUC = P(corrected scored above erroneous) over all pairs, mean over the seeds of an arm (as in aggregate_arms.py)."""
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
q, r24, r25 = sys.argv[1:4]
def load(d, arm): return [pd.read_csv(f"{d}/{arm}_seed{s}/real_scores_step3000.csv").sort_values("fid").reset_index(drop=True) for s in (42, 13, 7)]
A = {"qwen_four_row": load(q, "qwen_four_row"), "four_row (encoder, 24 Dec)": load(r24, "four_row"), "clean_cj (encoder, 24 Dec runs, files in server_25dec_clean_start)": load(r25, "clean_cj")}
fid = A["qwen_four_row"][0].fid.values
for v in A.values(): assert all((x.fid.values == fid).all() for x in v)
def auc(runs, i): return np.mean([roc_auc_score(np.r_[np.ones(len(i)), np.zeros(len(i))], np.r_[x.cor.values[i], x.err.values[i]]) for x in runs])
n = len(fid); allI = np.arange(n); rng = np.random.default_rng(0); B = [rng.integers(0, n, n) for _ in range(2000)]
for k, v in A.items(): b = [auc(v, i) for i in B]; print(f"{k}: AUC {auc(v, allI):.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]")
for k in list(A)[1:]:
    d = [auc(A["qwen_four_row"], i) - auc(A[k], i) for i in B]
    print(f"qwen_four_row minus {k}: {auc(A['qwen_four_row'], allI) - auc(A[k], allI):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]  (n={n} pairs, 2000 resamples, seed 0)")
