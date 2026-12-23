"""Two acceptance tests for any binary verifier: does it need the article, and does it flag real erroneous summaries?

1. Article dependence, Injected part. For the 600 Injected pairs of the mismatch sample of exp_summary_only.py
   (same pairs, same wrong articles, seed 0) the summary is scored with its own article, with no article, and with
   the article of another document. AUC per condition. A verifier that checks the source falls toward 0.5 without
   the right article.
2. Real erroneous summaries (real_error_summaries.csv: 265 of the five older models, 68 of the ten newer ones).
   Share with P(faithful) < 0.5. All of them contain an error, so this is a detection rate, not precision.

    VERIFIER_MODEL=<model dir> VERIFIER_TAG=<name> python exp_acceptance_tests.py
    without the variables the released verifier is scored (tag "released")
    -> acceptance_<tag>.jsonl (scores, resumable), acceptance_<tag>.json (results)
"""
import json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R, exp_summary_only as SO
tag = os.environ.get("VERIFIER_TAG", "released") if os.environ.get("VERIFIER_MODEL") else "released"
OUT = os.path.join(HERE, f"acceptance_{tag}.jsonl"); LIMIT = int(os.environ.get("ACCEPT_LIMIT", 0))
b = R.load_bench().set_index("uid"); inj = set(b.index[b.part == "MAFAT-Aug"])
mis = [j for j in SO.jobs() if j[0] == "mismatch" and j[1] in inj]
jobs = []
for _, uid, wrong, summ in mis:
    jobs += [(f"true|{uid}", b.premise[uid], summ), (f"empty|{uid}", "", summ), (f"mismatch|{uid}", wrong, summ)]
real = pd.read_csv(os.path.join(HERE, "real_error_summaries.csv"))
jobs += [(f"real|{i}", r.premise, r.summary) for i, r in enumerate(real.itertuples())]
# The 88 real error/correction pairs (dataset 8): the LLM summary with a verified error, and the same summary with that
# sentence corrected. Skipped when the file is not built. No model of experiments 1-8 trains on these pairs.
_pf = os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets", "8_real_error_pairs", "real_pairs.csv")
pairs8 = pd.read_csv(_pf) if os.path.exists(_pf) else None
if LIMIT: jobs = jobs[:LIMIT] + jobs[-LIMIT:]
if pairs8 is not None and not LIMIT:
    for x in pairs8.itertuples(): jobs += [(f"pair|{x.finding_id}|err", x.premise, x.hypothesis), (f"pair|{x.finding_id}|cor", x.premise, x.original_hypothesis)]
done = {}
if os.path.exists(OUT):
    for l in open(OUT): j = json.loads(l); done[j["k"]] = j["p"]
todo = [j for j in jobs if j[0] not in done]
print("jobs", len(jobs), "| to score", len(todo), flush=True)
if todo:
    tok, model = R.load_verifier()
    with open(OUT, "a") as fh:
        for i, (k, art, summ) in enumerate(todo):
            enc = tok(str(art), str(summ), return_tensors="pt", truncation="only_first", max_length=int(os.environ.get("EVAL_MAXLEN", 3072))).to(R.device())
            with torch.no_grad(): done[k] = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
            fh.write(json.dumps({"k": k, "p": done[k]}) + "\n"); fh.flush()
            if (i + 1) % 200 == 0: print(f"  {i + 1}/{len(todo)}", flush=True)
res = {"tag": tag}
for cond in ["true", "empty", "mismatch"]:
    u = [uid for _, uid, _, _ in mis if f"{cond}|{uid}" in done]
    y = b.y[u].to_numpy(); v = np.array([done[f"{cond}|{x}"] for x in u])
    res[f"injected_auc_{cond}_article"] = float(roc_auc_score(y, v)) if len(set(y)) == 2 else None; res[f"n_{cond}"] = len(u)
real["p"] = [done.get(f"real|{i}") for i in range(len(real))]; r = real.dropna(subset=["p"])
for g, x in [("all", r), ("older", r[r.group == "older"]), ("newer", r[r.group == "newer"])]:
    res[f"real_flagged_{g}"] = float((x.p < 0.5).mean()) if len(x) else None; res[f"real_n_{g}"] = len(x)
# The released verifier's training file contains 74 of the real-error articles (128 of the 333 summaries; 59 and 93
# when the article text is compared without normalising whitespace), each with its faithful reference. Report the rate on the other articles too, so "seen the article in training" is not a confound.
_rt = os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets", "1_binary_verifier_RELEASED_041225", "train.csv")
if os.path.exists(_rt):
    _n = lambda x: " ".join(str(x).split())
    seen = r.premise.map(_n).isin(set(pd.read_csv(_rt, usecols=["premise"]).premise.map(_n)))
    for g, x in [("article_in_released_training", r[seen]), ("article_not_in_released_training", r[~seen])]:
        res[f"real_flagged_{g}"] = float((x.p < 0.5).mean()) if len(x) else None; res[f"real_n_{g}"] = len(x)
if pairs8 is not None and not LIMIT:
    e = np.array([done[f"pair|{x}|err"] for x in pairs8.finding_id]); c = np.array([done[f"pair|{x}|cor"] for x in pairs8.finding_id])
    res.update(real_pairs_n=len(e), real_pairs_error_below_correction_005=float((c - e > 0.05).mean()), real_pairs_error_below_correction=float((c > e).mean()),
               real_pairs_error_flagged=float((e < 0.5).mean()), real_pairs_correction_flagged=float((c < 0.5).mean()))
json.dump(res, open(os.path.join(HERE, f"acceptance_{tag}.json"), "w"), indent=1); print(json.dumps(res, indent=1))
