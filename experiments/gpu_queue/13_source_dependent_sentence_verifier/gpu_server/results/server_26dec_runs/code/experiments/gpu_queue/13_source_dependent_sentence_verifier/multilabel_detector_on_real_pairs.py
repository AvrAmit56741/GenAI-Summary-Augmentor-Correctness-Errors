"""The released evidence-to-claim multi-label detector on the 92 real sentence pairs and on injected pairs / 2x2 rows (CPU)."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, ROOT + "/")
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from summary_augmentation.evidence_engine import rank_evidence
sys.path.insert(0, ROOT + "/experiments/gpu_queue/common")
P = os.path.expanduser("~/.cache/morphevalheb_models/hebrew-multilabel-correctness-error-detection-evidence-to-claim")
tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True); model = AutoModelForSequenceClassification.from_pretrained(P, trust_remote_code=True, torch_dtype=torch.float32).eval()
L = [model.config.id2label[i] for i in range(model.config.num_labels)]
def probs(E, S, bs=8):
    out = []
    for i in range(0, len(E), bs):
        e = tok([str(x) for x in E[i:i+bs]], [str(x) for x in S[i:i+bs]], return_tensors="pt", padding=True, truncation=True, max_length=512)
        with torch.no_grad(): out.append(torch.sigmoid(model(**e).logits.float()).numpy())
    return np.concatenate(out)
auc = lambda pos, neg: float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
import re
split = lambda t: [s for s in re.split(r"(?<=[.!?])\s+", str(t).strip()) if s.strip()]
D = ROOT + "/thesisdatasets/finetune_datasets/9_sentence_pairs/"
def own_ev(article, claim): return " ".join(s for s, _ in rank_evidence(claim, split(article), top_k=3, metric="sequence_matcher"))
def report(name, cor, err, fam=None):
    c, e = cor.max(1), err.max(1)       # error score = highest family probability
    print(f"{name}: n {len(c)} | AUC erroneous above corrected {auc(e, c):.3f} | erroneous higher by >0.05 {np.mean(e - c > .05):.3f}, lower by >0.05 {np.mean(c - e > .05):.3f} | flagged at 0.5: erroneous {np.mean(e >= .5):.3f} corrected {np.mean(c >= .5):.3f} | mean {e.mean():.3f} / {c.mean():.3f}")
    for t in (0.3, 0.7, 0.9): print(f"    threshold {t}: erroneous {np.mean(e >= t):.3f} corrected {np.mean(c >= t):.3f}")
    return c, e
real = pd.read_csv(D + "sent_real_pairs.csv")
for evname, ev in (("its own evidence retrieval", own_ev),):
    Ec = [ev(a, s) for a, s in zip(real.premise, real.original_hypothesis)]; Ee = [ev(a, s) for a, s in zip(real.premise, real.hypothesis)]
    pc, pe = probs(Ec, list(real.original_hypothesis)), probs(Ee, list(real.hypothesis)); c, e = report("REAL 92, " + evname, pc, pe)
    real["cor"], real["err"], real["top_err"] = c, e, [L[i] for i in pe.argmax(1)]; real[["finding_id", "family", "edit", "cor", "err", "top_err"]].to_csv("ml_real_scores.csv", index=False)
    print("    labelled family = top predicted family:", float((real.family == real.top_err).mean()).__round__(3))
q = pd.read_csv("evq_real_pairs.csv"); report("REAL 92, char n-gram evidence (my retrieval)", probs(list(q.E), list(q.s_plus)), probs(list(q.E_minus), list(q.s_minus)))
v = pd.read_csv("evq_validation.csv"); vq = v[v.E_cf.notna()].head(150)
report("INJECTED 150 held-out sentence pairs, real evidence", probs(list(vq.E), list(vq.s_plus)), probs(list(vq.E), list(vq.s_minus)))
report("INJECTED 150, evidence edited to match the erroneous sentence (should reverse)", probs(list(vq.E_cf), list(vq.s_plus)), probs(list(vq.E_cf), list(vq.s_minus)))
report("INJECTED 150, no evidence", probs(["-"] * 150, list(vq.s_plus)), probs(["-"] * 150, list(vq.s_minus)))
