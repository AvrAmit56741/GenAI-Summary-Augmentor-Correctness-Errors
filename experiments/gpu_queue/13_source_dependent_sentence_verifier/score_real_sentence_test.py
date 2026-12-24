import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import sys, numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
d = pd.read_csv("real_sent_test.csv"); dev = "mps"
for name, P in (("released", sys.argv[1]), ("new", sys.argv[2])):
    tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True); model = AutoModelForSequenceClassification.from_pretrained(P, trust_remote_code=True, torch_dtype=torch.float32).to(dev).eval(); out = []
    with torch.no_grad():
        for i in range(0, len(d), 32):
            e = tok(list(d.E[i:i+32].astype(str)), list(d.sentence[i:i+32].astype(str)), return_tensors="pt", truncation="only_first", max_length=512, padding=True).to(dev); out += torch.softmax(model(**e).logits.float(), -1)[:, 1].tolist()
    d[name] = out; del model
d.to_csv("real_sent_scored.csv", index=False)
from sklearn.metrics import roc_auc_score
for name in ("released", "new"):
    p = d[name].values; y = d.y.values
    print(f"{name:9s} sentence AUC (erroneous ranked below other) {roc_auc_score(y, -p):.3f} | flagged at 0.5: erroneous {np.mean(p[y == 1] < .5):.3f} other {np.mean(p[y == 0] < .5):.3f}")
    for g in ("older", "newer"):
        m = (d.group == g).values; print(f"     {g}: AUC {roc_auc_score(y[m], -p[m]):.3f} erroneous {np.mean(p[m & (y == 1)] < .5):.3f} other {np.mean(p[m & (y == 0)] < .5):.3f}")
    # within-summary: is the erroneous sentence among the lowest-scored sentences of its summary?
    top1 = top3 = n = 0; rk = []
    for _, g in d.groupby("sid"):
        if g.y.sum() == 0 or len(g) < 4: continue
        order = g[name].values.argsort(); yy = g.y.values[order]; n += 1; top1 += yy[0]; top3 += yy[:3].max(); rk.append(len(g))
    print(f"     within a summary ({n} summaries, median {int(np.median(rk))} sentences): lowest-scored sentence is a recorded error in {top1 / n:.3f}; one of the 3 lowest in {top3 / n:.3f}; chance {np.mean([g.y.mean() for _, g in d.groupby('sid') if g.y.sum() and len(g) >= 4]):.3f} / {np.mean([1 - np.prod([1 - g.y.sum() / (len(g) - i) for i in range(3)]) for _, g in d.groupby('sid') if g.y.sum() and len(g) >= 4]):.3f}")
