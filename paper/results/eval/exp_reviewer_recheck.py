"""Independent re-run for the reviewer audit (2026-12-22). Released binary verifier (NLI-hebrew-binary-correctness-metric),
fresh inference, no cached scores used except for comparison.

  A. Reproduction: 30 benchmark pairs and 30 real-error summaries re-scored and compared with the stored scores.
  B. Wrong-article test on a NEW sample (seed 1, not the seed-0 sample of exp_summary_only.py): 100 faithful +
     100 unfaithful Injected summaries, each with its own article, another document's article, and no article.
  C. Verified real errors in the verifier's native input (article + whole summary): the audit items with verdict
     OK or FIX, scored with the erroneous sentence in place and with the corrected sentence in place.

    ~/.cache/morphevalheb_env/bin/python3 exp_reviewer_recheck.py   -> reviewer_recheck.jsonl, reviewer_recheck.txt
"""
import json, os, re, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R

tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
ent = [i for i, l in model.config.id2label.items() if str(l).lower().startswith("entail")]
ent = int(ent[0]) if ent else 1   # training labels are [contradiction, entailment]; same fallback as run_eval.py
def p_faithful(article, summary):
    enc = tok(article, summary, return_tensors="pt", truncation="only_first", max_length=3072).to(R.device())
    with torch.no_grad():
        return float(torch.softmax(model(**enc).logits.float(), -1)[0, ent])

out = open(os.path.join(HERE, "reviewer_recheck.jsonl"), "w")
def rec(**k): out.write(json.dumps(k, ensure_ascii=False) + "\n"); out.flush()
log = []
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.append(s)

d = R.load_bench(); sc = pd.read_csv(os.path.join(HERE, "scores.csv"), usecols=["uid", "MorphEvalHeb"]).set_index("uid").MorphEvalHeb
# ---- A
rng = np.random.default_rng(1)
ids = rng.choice(len(d), 30, replace=False); diff = []
for u in ids:
    v = p_faithful(d.premise[u], d.hypothesis[u]); diff.append(abs(v - sc[u])); rec(part="A-bench", uid=int(u), new=v, stored=float(sc[u]))
say(f"A. benchmark reproduction: 30 pairs, max |new - stored| = {max(diff):.4f}, mean {sum(diff)/30:.4f}")
sv = pd.read_csv(os.path.join(HERE, "severity.csv")); sub = sv.sample(30, random_state=1); diff = []
for r in sub.itertuples():
    v = 1 - p_faithful(str(r.premise), str(r.generative_summary)); diff.append(abs(v - r.unfaithful_prob)); rec(part="A-real", doc=r.doc_id, new_unfaithful=v, stored=r.unfaithful_prob)
say(f"A. real-error reproduction: 30 summaries, max |new - stored| = {max(diff):.4f}, mean {sum(diff)/30:.4f}")
# ---- B
inj = d[d.part == "MAFAT-Aug"]; docs = inj.drop_duplicates("doc_id").set_index("doc_id").premise; all_ids = docs.index.to_numpy()
s = pd.concat([inj[inj.y == 1].sample(100, random_state=1), inj[inj.y == 0].sample(100, random_state=1)])
rows = []
for r in s.itertuples():
    other = r.doc_id
    while other == r.doc_id: other = all_ids[rng.integers(len(all_ids))]
    row = dict(uid=int(r.uid), y=int(r.y), true=float(sc[r.uid]), wrong=p_faithful(docs[other], r.hypothesis), none=p_faithful("", r.hypothesis))
    rows.append(row); rec(part="B", **row)
b = pd.DataFrame(rows)
for c in ["true", "wrong", "none"]:
    say(f"B. Injected, article = {c:5s}: AUC {roc_auc_score(b.y, b[c]):.3f} | faithful accepted {(b[b.y==1][c] > 0.5).mean():.1%} | unfaithful rejected {(b[b.y==0][c] <= 0.5).mean():.1%}  (n=100+100, seed 1)")
# ---- C
items = [i for i in json.load(open(os.path.join(HERE, "posttrain_audit", "items.json"))) if i["verdict"] in ("OK", "FIX")]
cand = {str(c["finding_id"]): c for c in json.load(open(os.path.join(HERE, "posttrain_audit", "candidates.json")))}
norm = lambda x: re.sub(r"\s+", " ", str(x)).strip(); rows = []
for i in items:
    c = cand.get(str(i["finding_id"]))
    if not c or norm(i["err_sentence"]) not in norm(c["summary"]): continue
    full = norm(c["summary"]); fixed = full.replace(norm(i["err_sentence"]), norm(i["correct_sentence"]), 1)
    row = dict(finding=i["finding_id"], gen=i["model"], family=i["family"], verdict=i["verdict"], uncertain=i["uncertain"],
               p_err=p_faithful(c["article"], full), p_fix=p_faithful(c["article"], fixed))
    rows.append(row); rec(part="C", **row)
c = pd.DataFrame(rows)
say(f"C. verified real errors, whole summary: n={len(c)} | flagged as unfaithful (p<0.5): {(c.p_err < 0.5).mean():.1%} ({int((c.p_err < 0.5).sum())}/{len(c)})"
    f" | corrected version flagged: {(c.p_fix < 0.5).mean():.1%} | erroneous scored below corrected: {(c.p_err < c.p_fix).mean():.1%} | median p_err {c.p_err.median():.3f}, median p_fix {c.p_fix.median():.3f}")
say("C. by generator:", c.groupby("gen").apply(lambda g: f"{int((g.p_err<0.5).sum())}/{len(g)}").to_dict())
open(os.path.join(HERE, "reviewer_recheck.txt"), "w").write("\n".join(log) + "\n")
