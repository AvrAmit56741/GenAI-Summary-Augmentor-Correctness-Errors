"""Agreement and results for the human annotation of real LLM summaries (gap A1).

    ~/.cache/morphevalheb_env/bin/python3 compute_agreement.py [sheet_annotator_A.csv sheet_annotator_B.csv]

Prints: Cohen's kappa on faithful/unfaithful, raw agreement, each annotator's unfaithful rate, the share of
LLM-flagged summaries that each annotator confirms (precision of the LLM judges), the share of unflagged summaries in
which annotators find an error (what the judges missed), and the verifier's AUC against the human label where both
annotators agree. Writes annotation_results.txt.
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
fa, fb = (sys.argv[1:3] if len(sys.argv) >= 3 else [os.path.join(HERE, f"sheet_annotator_{x}.csv") for x in "AB"])
col = "faithful (yes/no)"
def load(p):
    d = pd.read_csv(p, encoding="utf-8-sig").set_index("item_id")
    v = d[col].astype(str).str.strip().str.lower().map({"yes": 1, "y": 1, "כן": 1, "no": 0, "n": 0, "לא": 0})
    return v
a, b = load(fa), load(fb); key = pd.read_csv(os.path.join(HERE, "key_DO_NOT_SHARE.csv"), encoding="utf-8-sig").set_index("item_id")
both = a.notna() & b.notna(); out = [f"items {len(key)} | annotated by A {int(a.notna().sum())}, by B {int(b.notna().sum())}, by both {int(both.sum())}"]
if both.sum() < 2: sys.exit("\n".join(out) + "\nnot enough doubly annotated items yet")
x, y = a[both].astype(int), b[both].astype(int)
out.append(f"faithful/unfaithful: raw agreement {np.mean(x == y):.3f} | Cohen's kappa {cohen_kappa_score(x, y):.3f}")
out.append(f"unfaithful rate: A {1 - x.mean():.3f} | B {1 - y.mean():.3f}")
k = key.loc[x.index]
for g in k.group.unique():
    m = (k.group == g).values
    out.append(f"{g:16s} n={m.sum():3d} | judged unfaithful by A {1 - x[m].mean():.3f}, by B {1 - y[m].mean():.3f}, by both {np.mean((x[m] == 0) & (y[m] == 0)):.3f}, by neither {np.mean((x[m] == 1) & (y[m] == 1)):.3f}")
agree = (x == y).values; lab = x[agree]; p = k.verifier_p_faithful[agree]; ok = p.notna().values
if ok.sum() > 5 and lab[ok].nunique() == 2: out.append(f"verifier vs agreed human label (items with a stored verifier score, n={ok.sum()}): AUC {roc_auc_score(lab[ok], p[ok]):.3f}; flagged (P<0.5) among human-unfaithful {np.mean(p[ok][lab[ok] == 0] < 0.5):.3f}")
else: out.append("verifier vs human label: needs verifier scores for both classes (score the unflagged items with paper/results/eval/run_eval.py first)")
open(os.path.join(HERE, "annotation_results.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
