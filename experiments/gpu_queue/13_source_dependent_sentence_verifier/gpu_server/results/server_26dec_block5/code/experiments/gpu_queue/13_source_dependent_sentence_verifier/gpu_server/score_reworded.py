"""Score verifiers on the original and on the reworded evidence. Usage (in the data folder): score_reworded.py name=<model folder> ..."""
import sys, numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
vq = pd.read_csv("evq_validation_reworded.csv"); real = pd.read_csv("evq_real_pairs_reworded.csv")
auc = lambda pos, neg: float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
print("| Verifier | Evidence | Items | Two sources AUC | All four rows right | Real pairs: err / corr flagged | Real pairs AUC | Err below corr |\n|---|---|---|---|---|---|---|---|")
for spec in sys.argv[1:]:
    name, path = spec.split("=", 1); tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True); model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to(dev).eval()
    def score(E, S, bs=16):
        o = []
        with torch.no_grad():
            for i in range(0, len(E), bs): o += torch.softmax(model(**tok([str(x) for x in E[i:i + bs]], [str(x) for x in S[i:i + bs]], return_tensors="pt", truncation="only_first", max_length=512, padding=True).to(dev)).logits.float(), -1)[:, 1].tolist()
        return np.array(o)
    for label, e, ecf, em, mv, mr in (("original", "E", "E_cf", "E_minus", None, None), ("reworded, all", "E_rw", "E_cf_rw", "E_minus_rw", None, None),
                                      ("reworded, key words no longer verbatim", "E_rw", "E_cf_rw", "E_minus_rw", ~vq.key_words_verbatim, ~real.key_words_verbatim), ("reworded, key words still verbatim", "E_rw", "E_cf_rw", "E_minus_rw", vq.key_words_verbatim, real.key_words_verbatim)):
        v = vq if mv is None else vq[mv]; r = real if mr is None else real[mr]
        if len(v) < 5: print(f"| {name} | {label} | {len(v)} | too few | | | | |"); continue
        a, b, c, d = score(list(v[e]), list(v.s_plus)), score(list(v[e]), list(v.s_minus)), score(list(v[ecf]), list(v.s_minus)), score(list(v[ecf]), list(v.s_plus))
        cor, err = score(list(r[e]), list(r.s_plus)), score(list(r[em]), list(r.s_minus))
        print(f"| {name} | {label} | {len(v)} / {len(r)} | {auc(np.r_[a, c], np.r_[d, b]):.2f} | {100 * np.mean((a >= .5) & (b < .5) & (c >= .5) & (d < .5)):.0f}% | {100 * (err < .5).mean():.0f} / {100 * (cor < .5).mean():.0f} | {auc(cor, err):.2f} | {100 * (err < cor).mean():.0f}% |", flush=True)
    del model
print("\nItems: four-row items / real pairs. The rewordings were written by an LLM: read reworded_sample_to_read.csv before using this table.")
