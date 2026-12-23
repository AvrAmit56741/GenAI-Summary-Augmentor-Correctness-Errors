"""Side-effect checks of the small model trained from the released verifier (gate test 3, rerun with saving)."""
import os, sys, json, numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")); E = REPO + "/paper/results/eval"
sys.path.insert(0, E); import run_eval as R
from transformers import AutoModelForSequenceClassification, AutoTokenizer
NEW, OLD = sys.argv[1], os.path.expanduser("~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric")
def load(p):
    return AutoTokenizer.from_pretrained(p, trust_remote_code=True), AutoModelForSequenceClassification.from_pretrained(p, trust_remote_code=True, torch_dtype=torch.float32).to(R.device()).eval()
def score(tm, A, Sx, bs=2):
    tok, m = tm; A, Sx = list(map(str, A)), list(map(str, Sx)); out = np.zeros(len(A)); order = np.argsort([len(a) + len(s) for a, s in zip(A, Sx)])
    for i in range(0, len(order), bs):
        ix = order[i:i + bs]; enc = tok([A[j] for j in ix], [Sx[j] for j in ix], return_tensors="pt", padding=True, truncation="only_first", max_length=3072).to(R.device())
        with torch.no_grad(): out[ix] = torch.softmax(m(**enc).logits.float(), -1)[:, 1].cpu().numpy()
        if R.device() == "mps": torch.mps.empty_cache()
    return out
SM = os.environ.get("SMOKE") == "1"; OUTD = os.environ.get("OUTD", os.path.dirname(NEW.rstrip("/")))
res = {}; new = load(NEW)
b = R.load_bench()
if SM: b = b.groupby(["part", "y"]).head(3).reset_index(drop=True)
pn = score(new, b.premise, b.hypothesis); po = pd.read_csv(E + "/scores.csv").set_index("uid").MorphEvalHeb.reindex(b.uid).values
for part, name in (("MAFAT-Aug", "Injected"), ("mFACT-He", "Natural")):
    k = (b.part == part).values; f = k & (b.y == 1).values
    res[name] = dict(n=int(k.sum()), auc_released=round(roc_auc_score(b.y[k], po[k]), 4), auc_new=round(roc_auc_score(b.y[k], pn[k]), 4),
                     faithful_flagged_released=round(float((po[f] < .5).mean()), 4), faithful_flagged_new=round(float((pn[f] < .5).mean()), 4),
                     unfaithful_flagged_released=round(float((po[k & ~f] < .5).mean()), 4), unfaithful_flagged_new=round(float((pn[k & ~f] < .5).mean()), 4))
    print(name, res[name], flush=True)
np.save(OUTD + "/gate_model_bench_scores.npy", pn)
del new; old = load(OLD); new = load(NEW)
r = pd.read_csv(E + "/real_error_summaries.csv")
if SM: r = r.groupby("group").head(3).reset_index(drop=True)
ro, rn = score(old, r.premise, r.summary), score(new, r.premise, r.summary)
for g in list(r.group.unique()) + ["all"]:
    k = np.ones(len(r), bool) if g == "all" else (r.group == g).values
    res["real_" + str(g)] = dict(n=int(k.sum()), flagged_released=round(float((ro[k] < .5).mean()), 4), flagged_new=round(float((rn[k] < .5).mean()), 4))
    print("real", g, res["real_" + str(g)], flush=True)
J = [x for x in json.load(open(E + "/finder_20261223_run50_gemini_openrouter.json")) if x["judge_ok"]]
if SM: J = [x for x in J if x["findings"]][:2] + [x for x in J if not x["findings"]][:2]
jn = score(new, [x["premise"] for x in J], [x["generative_summary"] for x in J]); jo = score(old, [x["premise"] for x in J], [x["generative_summary"] for x in J]); e = np.array([len(x["findings"]) > 0 for x in J])
res["gemini_today"] = dict(with_findings=int(e.sum()), clean=int((~e).sum()), flagged_err_released=int((jo[e] < .5).sum()), flagged_err_new=int((jn[e] < .5).sum()),
                           flagged_clean_released=int((jo[~e] < .5).sum()), flagged_clean_new=int((jn[~e] < .5).sum()), auc_released=round(roc_auc_score(~e, jo), 3), auc_new=round(roc_auc_score(~e, jn), 3))
print("gemini_today", res["gemini_today"], flush=True)
h = pd.read_csv(REPO + "/thesisdatasets/finetune_datasets/6_verifier_retrain_balanced_errors/eval_balanced_heldout.csv")
ref = h[h.label == "entailment"]; neg = h[h.label != "entailment"].groupby("neg_type").head(3 if SM else 150)
refs = ref.drop_duplicates(["doc_id", "hypothesis"]); so = dict(zip(zip(refs.doc_id, refs.hypothesis), score(old, refs.premise, refs.hypothesis))); sn = dict(zip(zip(refs.doc_id, refs.hypothesis), score(new, refs.premise, refs.hypothesis)))
no, nn = score(old, neg.premise, neg.hypothesis), score(new, neg.premise, neg.hypothesis)
key = list(zip(neg.doc_id, neg.original_hypothesis)); ok = np.array([k in so for k in key])
for g in sorted(neg.neg_type.unique()):
    k = (neg.neg_type == g).values & ok; oo = np.array([so[key[i]] for i in np.where(k)[0]]); on = np.array([sn[key[i]] for i in np.where(k)[0]])
    res["pairs_" + g] = dict(n=int(k.sum()), margin_released=round(float((oo - no[k] > .05).mean()), 3), margin_new=round(float((on - nn[k] > .05).mean()), 3))
    print("pairs", g, res["pairs_" + g], flush=True)
res["heldout_faithful_flagged"] = dict(n=len(refs), released=round(float(np.mean([v < .5 for v in so.values()])), 4), new=round(float(np.mean([v < .5 for v in sn.values()])), 4))
print(res["heldout_faithful_flagged"]); json.dump(res, open(OUTD + "/gate_model_checks.json", "w"), indent=1)
