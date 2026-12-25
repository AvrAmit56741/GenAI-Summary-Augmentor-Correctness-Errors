"""Deterministic scoring with a trained (evidence, sentence) reader: the sentence is scored against every window of the article
and the best-supported window counts (supported if ANY passage supports it). Compared with one retrieved evidence passage."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import sys, os, numpy as np, pandas as pd, torch
sys.path.insert(0, ROOT + "/experiments/gpu_queue/common")
from sentences import split_sentences
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import importlib.util; spec = importlib.util.spec_from_file_location("b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_evidence_rows.py")); b = importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
P = sys.argv[1]; dev = "mps"; tok = AutoTokenizer.from_pretrained(P, trust_remote_code=True); model = AutoModelForSequenceClassification.from_pretrained(P, trust_remote_code=True, torch_dtype=torch.float32).to(dev).eval()
def score(E, S, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(E), bs):
            e = tok(list(E[i:i+bs]), list(S[i:i+bs]), return_tensors="pt", truncation="only_first", max_length=512, padding=True).to(dev); out += torch.softmax(model(**e).logits.float(), -1)[:, 1].tolist()
    return np.array(out)
def windows(article, w):
    s = [x for x in split_sentences(article) if len(x.split()) >= 3] or [str(article)]
    return [" ".join(s[i:i + w]) for i in range(0, max(1, len(s) - w + 1))]
D = ROOT + "/thesisdatasets/finetune_datasets/9_sentence_pairs/"
real = pd.read_csv(D + "sent_real_pairs.csv"); res = {}
def variants(article, sent):
    out = {f"top{k}": score([b.evidence(article, sent, k)], [sent])[0] for k in (1, 3, 5, 8)}
    for w in (1, 2, 3):
        W = windows(article, w); p = score(W, [sent] * len(W)); out[f"best window of {w}"] = p.max(); out[f"mean of 3 best windows of {w}"] = np.sort(p)[-3:].mean()
    out["max(top3, best window of 2)"] = max(out["top3"], out["best window of 2"])
    return out
C = pd.DataFrame([variants(r.premise, r.original_hypothesis) for r in real.itertuples()]); E = pd.DataFrame([variants(r.premise, r.hypothesis) for r in real.itertuples()])
auc = lambda p, n: float(np.mean([(a > x) + .5 * (a == x) for a in p for x in n]))
for k in C.columns:
    c, e = C[k].values, E[k].values; best = max(((np.mean(e < t) - np.mean(c < t)), t) for t in np.unique(np.r_[c, e]))
    print(f"{k:30s} AUC {auc(c, e):.3f} | at 0.5: erroneous {np.mean(e < .5):.2f} corrected {np.mean(c < .5):.2f} | erroneous lower by >.05 {np.mean(c - e > .05):.2f} higher {np.mean(e - c > .05):.2f} | best gap at any threshold {best[0]:.2f} (t={best[1]:.2f})")
C.add_prefix("cor ").join(E.add_prefix("err ")).assign(fid=real.finding_id).to_csv("windows_" + os.path.basename(P.rstrip("/").replace("/model", "")) + ".csv", index=False)
