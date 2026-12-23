"""Per-family recall on sparse errors (one, two or three corrupted claims in a reference summary), held-out articles.

Scores an evaluation file built by thesisdatasets/finetune_datasets/4_verifier_retrain_sparse_errors/
build_sparse_error_dataset.py with a binary verifier. Threshold: 5th percentile of the scores of the file's faithful
summaries (5% false alarms); 0.5 is reported too. Works for the released model and for any retrained one.

    python exp_sparse_eval.py [eval_csv] [model_dir_or_name] [tag]
    defaults: eval_sparse_all_validation_docs.csv, NLI-hebrew-binary-correctness-metric, released
    -> sparse_eval_<tag>.jsonl (row scores), sparse_eval_<tag>_by_family.csv, sparse_eval_<tag>.txt
"""
import json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
DATA = os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets", "4_verifier_retrain_sparse_errors")
csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "eval_sparse_all_validation_docs.csv")
name = sys.argv[2] if len(sys.argv) > 2 else "NLI-hebrew-binary-correctness-metric"
tag = sys.argv[3] if len(sys.argv) > 3 else "released"
OUT = os.path.join(HERE, f"sparse_eval_{tag}.jsonl")
d = pd.read_csv(csv).reset_index(names="row")
done = {}
if os.path.exists(OUT):
    for l in open(OUT): r = json.loads(l); done[r["row"]] = r["p"]
if len(done) < len(d):
    if os.path.isdir(name):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(name, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
    else:
        tok, model = R.load_cls(name)
    with open(OUT, "a") as fh:
        for i, r in enumerate(d.itertuples()):
            if r.row in done: continue
            enc = tok(r.premise, r.hypothesis, return_tensors="pt", truncation="only_first", max_length=int(os.environ.get("EVAL_MAXLEN", 3072))).to(R.device())
            with torch.no_grad(): p = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
            done[r.row] = p; fh.write(json.dumps({"row": int(r.row), "p": p}) + "\n"); fh.flush()
            if (i + 1) % 100 == 0: print(f"  {i + 1}/{len(d)}", flush=True)
d["p"] = d.row.map(done)
pos = d[d.label == "entailment"]; thr = float(np.quantile(pos.p, 0.05))
def wil(k, n, z=1.96):
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return c - h, c + h
rows = []
for kind in ["single", "k2", "k3"]:
    x = d[d.neg_type == kind]
    if len(x):
        lo, hi = wil(int((x.p < thr).sum()), len(x))
        rows.append(dict(set=kind, family="all", n=len(x), articles=x.doc_id.nunique(), flagged_5fa=(x.p < thr).mean(), ci_lo=lo, ci_hi=hi, flagged_05=(x.p < 0.5).mean(),
                         auc=roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(x))], np.r_[pos.p, x.p])))
s = d[d.neg_type == "single"]
for f, x in sorted(s.groupby("error_types"), key=lambda t: -len(t[1])):
    lo, hi = wil(int((x.p < thr).sum()), len(x))
    rows.append(dict(set="single", family=f, n=len(x), articles=x.doc_id.nunique(), flagged_5fa=(x.p < thr).mean(), ci_lo=lo, ci_hi=hi, flagged_05=(x.p < 0.5).mean(), auc=np.nan))
t = pd.DataFrame(rows); t.to_csv(os.path.join(HERE, f"sparse_eval_{tag}_by_family.csv"), index=False)
fam = t[(t.set == "single") & (t.family != "all")]
big = fam[fam.n >= 30]
txt = (f"model {name} | file {os.path.basename(csv)} | {len(pos)} faithful summaries, threshold P(faithful) < {thr:.4f} (5% false alarms)\n"
       f"macro average over families (single errors): {fam.flagged_5fa.mean():.3f} over {len(fam)} families; "
       f"{big.flagged_5fa.mean():.3f} over the {len(big)} families with n >= 30\n\n" + t.round(3).to_string(index=False) + "\n")
open(os.path.join(HERE, f"sparse_eval_{tag}.txt"), "w").write(txt); print(txt)
