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
    if os.path.exists("single_edit_test.csv"):      # one wrong word, by kind of edit, in the format of train.py
        se = pd.read_csv("single_edit_test.csv"); se = se.assign(cor=score(list(se.E), list(se.s_plus)), err=score(list(se.E_minus), list(se.s_minus)))
        one = lambda x: dict(n=len(x), edited_flagged=float((x.err < .5).mean()), faithful_flagged=float((x.cor < .5).mean()), auc=auc(x.cor.values, x.err.values), edited_below_faithful=float((x.err < x.cor).mean()))
        r["single_edit"] = dict(all=one(se), **{k: one(x) for k, x in se.groupby("kind")})
    if os.path.exists("role_swap_test.csv"):      # the same words in both passages, in the format of train.py
        rw = pd.read_csv("role_swap_test.csv"); rw = rw.assign(a=score(list(rw.E), list(rw.s_plus)), b=score(list(rw.E), list(rw.s_minus)), c=score(list(rw.E_cf), list(rw.s_minus)), d=score(list(rw.E_cf), list(rw.s_plus)))
        sw = lambda x: dict(n=len(x), two_sources_auc=auc(np.r_[x.a.values, x.c.values], np.r_[x.d.values, x.b.values]), preference_reverses=float(((x.a > x.b) & (x.c > x.d)).mean()), all_four_right=float(((x.a >= .5) & (x.b < .5) & (x.c >= .5) & (x.d < .5)).mean()))
        r["role_swap"] = dict(all=sw(rw), **{k: sw(x) for k, x in rw.groupby("kind")})
    if os.path.exists("real_four_row_test.csv"):
        rq = pd.read_csv("real_four_row_test.csv"); qa, qb, qc, qd = score(list(rq.E), list(rq.s_plus)), score(list(rq.E), list(rq.s_minus)), score(list(rq.E_cf), list(rq.s_minus)), score(list(rq.E_cf), list(rq.s_plus))
        r["real_four_row"] = dict(n=len(rq), two_sources_auc=auc(np.r_[qa, qc], np.r_[qd, qb]), preference_reverses=float(((qa > qb) & (qc > qd)).mean()), all_four_right=float(((qa >= .5) & (qb < .5) & (qc >= .5) & (qd < .5)).mean()))
    open(f"{out}/log.jsonl", "w").write(json.dumps(r) + "\n"); open(f"{out}/done", "w").close(); print(json.dumps(r), flush=True); del model
