import os, sys, json, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer
M = os.path.expanduser("~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric")
d = R.load_bench(); d = d[d.part == "MAFAT-Aug"].copy()
tok = AutoTokenizer.from_pretrained(M, trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(M, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
d = d.assign(_l=d.hypothesis.str.len()).sort_values("_l"); ps = []
for i in range(0, len(d), 16):
    b = d.iloc[i:i+16]
    enc = tok([""]*len(b), list(b.hypothesis), return_tensors="pt", padding=True, truncation=True, max_length=3072).to(R.device())
    with torch.no_grad(): ps += torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().tolist()
d["p0"] = ps
own = pd.read_csv(os.path.join(os.path.dirname(R.__file__), "scores.csv"))
col = [c for c in own.columns if "morph" in c.lower()][:3]; print("own-score columns", col)
d.to_csv(os.path.join(os.path.dirname(__file__), "noarticle_injected_scores.csv"), columns=["uid","y","error_types","p0"], index=False)
pos = d[d.y == 1]; neg = d[d.y == 0]
et = neg.error_types.astype(str)
nfam = et.apply(lambda s: len([x for x in s.replace("[","").replace("]","").replace("'","").split(",") if x.strip()]))
def auc(sub, name):
    y = np.r_[np.ones(len(pos)), np.zeros(len(sub))]; p = np.r_[pos.p0.values, sub.p0.values]
    thr = np.quantile(pos.p0.values, 0.05)
    print(f"{name:45s} n_neg={len(sub):5d}  AUC no-article={roc_auc_score(y,p):.3f}  flagged@5%FA={np.mean(sub.p0.values<thr):.3f}")
print("faithful", len(pos), "sample error_types:", et.iloc[0][:120])
auc(neg, "all negatives")
num = et.str.contains("number_swap"); ng = et.str.contains("sentence_negation")
auc(neg[~num], "no number edit"); auc(neg[~ng], "no negation"); auc(neg[~num & ~ng], "no number edit and no negation")
auc(neg[num & ng], "number edit and negation")
for lo, hi in [(1,1),(2,3),(4,6),(7,9),(10,99)]:
    s = neg[(nfam>=lo)&(nfam<=hi)]
    if len(s): auc(s, f"{lo}-{hi} families")
