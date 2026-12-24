"""Existing NLI models on exactly the input of MorphEvalHeb-Sent (three evidence sentences, one summary sentence), no training.
Usage (in the data folder): baselines_same_evidence.py <outputs dir> name=hub_id:entailment_index ...
Writes one finished run per model, in the format of train.py, so that aggregate_arms.py lists it."""
import sys, os, json, numpy as np, pandas as pd, torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
ROOT = sys.argv[1]; dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
va = pd.read_csv("evq_validation.csv"); vq = va[va.E_cf.notna()].drop_duplicates(["doc_id", "s_plus", "s_minus"]); real = pd.read_csv("evq_real_pairs.csv"); ra = pd.read_csv("real_sent_test.csv")
auc = lambda pos, neg: float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
for spec in sys.argv[2:]:
    name, rest = spec.split("=", 1); hub, idx = rest.rsplit(":", 1); out = f"{ROOT}/base_{name}"
    if os.path.exists(f"{out}/done"): print("already done:", name); continue
    os.makedirs(out, exist_ok=True)
    try: tok = AutoTokenizer.from_pretrained(hub, trust_remote_code=True); model = AutoModelForSequenceClassification.from_pretrained(hub, trust_remote_code=True).to(dev).eval()
    except Exception as ex: print(f"SKIPPED {name}: cannot load {hub}: {str(ex)[:200]}", flush=True); continue
    def score(E, S, bs=32):
        o = []
        with torch.no_grad():
            for i in range(0, len(E), bs):
                e = tok([str(x) for x in E[i:i + bs]], [str(x) for x in S[i:i + bs]], return_tensors="pt", truncation="only_first", max_length=512, padding=True).to(dev)
                o += torch.softmax(model(**e).logits.float(), -1)[:, int(idx)].tolist()
        return np.array(o)
    a, b, c, d = (score(list(vq[e]), list(vq[s])) for e, s in (("E", "s_plus"), ("E", "s_minus"), ("E_cf", "s_minus"), ("E_cf", "s_plus")))
    cor, err = score(list(real.E), list(real.s_plus)), score(list(real.E_minus), list(real.s_minus)); p = score(list(ra.E.astype(str)), list(ra.sentence.astype(str)))
    pd.DataFrame(dict(fid=real.fid, fold=real.fold, family=real.family, cor=cor, err=err)).to_csv(f"{out}/real_scores_step0.csv", index=False)
    ra.assign(p=p)[["sid", "doc_id", "finding_id", "y", "p"]].to_csv(f"{out}/real_sent_all_step0.csv", index=False)
    r = dict(step=0, model=hub, labels=str(model.config.id2label), val_quads_distinct=dict(n=len(vq), same_sentence_two_sources_auc=auc(np.r_[a, c], np.r_[d, b])), real_all=dict(auc=auc(cor, err), err_below_cor=float((err < cor).mean())))
    open(f"{out}/log.jsonl", "w").write(json.dumps(r) + "\n"); open(f"{out}/done", "w").close(); print(json.dumps(r), flush=True); del model
