"""Summary-only shortcut audit of the binary verifier (round-4 triage, experiment 1).

Question: does MorphEvalHeb compare the summary with the article, or can it tell faithful from unfaithful summaries
from the summary alone (ungrammaticality, odd collocations, rewrite style)? Classic hypothesis-only test for NLI
artifacts, applied to the released verifier without retraining.

Conditions, same summaries and labels as the benchmark:
  true      : the real article (scores.csv, paper setting)
  empty     : article replaced by an empty string                      (all 4,024 pairs)
  mismatch  : article replaced by the article of a DIFFERENT document  (600 Injected + 600 Natural, seed 0)

A source-sensitive verifier should fall to AUC ~0.5 under `empty`, and under `mismatch` should reject almost every
summary (faithful ones included), since none is supported by the wrong article.

    python exp_summary_only.py score     -> cache/summary_only.jsonl (resumable)
    python exp_summary_only.py analyze   -> summary_only.csv
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "summary_only.jsonl")
N_MIS = 600


def jobs():
    d = R.load_bench()
    out = [("empty", int(r.uid), "", r.hypothesis) for r in d.itertuples()]
    rng = np.random.default_rng(0)
    for part in ["MAFAT-Aug", "mFACT-He"]:
        p = d[d.part == part]
        key = "doc_id" if part == "MAFAT-Aug" else "uid"
        docs = p.drop_duplicates(key).set_index(key).premise
        ids = docs.index.to_numpy()
        s = p.groupby("y", group_keys=False).apply(lambda g: g.sample(min(len(g), N_MIS // 2), random_state=0))
        for r in s.itertuples():
            own = getattr(r, key)
            other = own
            while other == own:
                other = ids[rng.integers(len(ids))]
            out.append(("mismatch", int(r.uid), docs[other], r.hypothesis))
    return out


def score(bs=8):
    import torch
    done = set()
    if os.path.exists(CACHE):
        done = {(j["cond"], j["uid"]) for j in map(json.loads, open(CACHE))}
    todo = [j for j in jobs() if (j[0], j[1]) not in done]
    todo.sort(key=lambda j: len(j[2]))                       # short inputs first, similar lengths batched
    print("to score", len(todo), flush=True)
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    t0 = time.time()
    i = 0
    while i < len(todo):
        ch = todo[i:i + (bs if len(todo[i][2]) < 2000 else 2)]
        enc = tok([c[2] for c in ch], [c[3] for c in ch], return_tensors="pt", padding=True,
                  truncation="only_first", max_length=3072).to(R.device())
        with torch.no_grad():
            p = torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy()
        with open(CACHE, "a") as fh:
            for c, v in zip(ch, p):
                fh.write(json.dumps({"cond": c[0], "uid": c[1], "v": float(v)}) + "\n")
        i += len(ch)
        if (i // 2) % 100 == 0 or i >= len(todo):
            print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def boot_auc(y, v, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    g = pd.Series(groups).reset_index(drop=True)
    idx = g.groupby(g).indices
    keys = list(idx)
    out = []
    for _ in range(n):
        ii = np.concatenate([idx[keys[k]] for k in rng.integers(len(keys), size=len(keys))])
        if len(set(y[ii])) == 2:
            out.append(roc_auc_score(y[ii], v[ii]))
    return np.percentile(out, [2.5, 97.5])


def analyze():
    d = R.load_bench()[["uid", "part", "y", "doc_id", "method"]]
    s = pd.read_csv(os.path.join(HERE, "scores.csv"))[["uid", "MorphEvalHeb"]]
    c = pd.DataFrame([json.loads(x) for x in open(CACHE)]).drop_duplicates(["cond", "uid"], keep="last")
    w = c.pivot(index="uid", columns="cond", values="v").reset_index()
    m = d.merge(s, on="uid").merge(w, on="uid", how="left").rename(columns={"MorphEvalHeb": "true"})
    m["grp"] = m.doc_id.fillna(m.uid.astype(str))
    rows = []
    for part in ["MAFAT-Aug", "mFACT-He"]:
        p = m[m.part == part]
        for cond in ["true", "empty", "mismatch"]:
            for scope, q in [("all scored", p.dropna(subset=[cond])), ("mismatch sample", p.dropna(subset=["mismatch"]))]:
                if cond == "mismatch" and scope == "all scored":
                    continue
                q = q.dropna(subset=[cond])
                y, v = q.y.to_numpy(), q[cond].to_numpy()
                lo, hi = boot_auc(y, v, q.grp.to_numpy())
                rows.append({"part": {"MAFAT-Aug": "Injected", "mFACT-He": "Natural"}[part], "article": cond,
                             "scope": scope, "n": len(q), "auc": roc_auc_score(y, v), "ci_lo": lo, "ci_hi": hi,
                             "mean_p_faithful_on_faithful": v[y == 1].mean(),
                             "mean_p_faithful_on_unfaithful": v[y == 0].mean(),
                             "share_faithful_accepted": (v[y == 1] >= .5).mean(),
                             "share_unfaithful_rejected": (v[y == 0] < .5).mean()})
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(HERE, "summary_only.csv"), index=False)
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))
    inj = m[(m.part == "MAFAT-Aug") & (m.y == 1)].dropna(subset=["empty"])
    inj = inj.assign(kind=np.where(inj.method.isna(), "original reference", "rewrite"))
    print("\nInjected faithful, no article, P(faithful) by kind:\n", inj.groupby("kind")["empty"].agg(["size", "mean", "median"]).round(3))


if __name__ == "__main__":
    if sys.argv[1] in ("score", "analyze"):
        {"score": score, "analyze": analyze}[sys.argv[1]]()


def cross(n=150):
    """Control: pair each summary with an article from the OTHER benchmark part (cond `cross`), and score random
    article sentences from a different document as a 'summary' (cond `foreign`, uid = -index)."""
    import torch
    d = R.load_bench()
    rng = np.random.default_rng(1)
    A = {p: d[d.part == p].drop_duplicates("premise").premise.to_numpy() for p in ["MAFAT-Aug", "mFACT-He"]}
    jobs_ = []
    for part, other in [("MAFAT-Aug", "mFACT-He"), ("mFACT-He", "MAFAT-Aug")]:
        s = d[d.part == part].groupby("y", group_keys=False).apply(lambda g: g.sample(n, random_state=1))
        for r in s.itertuples():
            jobs_.append(("cross", int(r.uid), A[other][rng.integers(len(A[other]))], r.hypothesis))
    m = A["MAFAT-Aug"]
    for k in range(200):                       # fluent Hebrew text unrelated to the article: 3 sentences of another article
        i, j = rng.choice(len(m), 2, replace=False)
        sents = [x.strip() for x in m[j].split(". ") if 40 < len(x) < 300][:3]
        if len(sents) == 3:
            jobs_.append(("foreign", -(k + 1), m[i], ". ".join(sents) + "."))
    done = {(j["cond"], j["uid"]) for j in map(json.loads, open(CACHE))}
    jobs_ = [j for j in jobs_ if (j[0], j[1]) not in done]
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    for c in jobs_:
        enc = tok(c[2], c[3], return_tensors="pt", truncation="only_first", max_length=3072).to(R.device())
        with torch.no_grad():
            v = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
        with open(CACHE, "a") as fh:
            fh.write(json.dumps({"cond": c[0], "uid": c[1], "v": v}) + "\n")
    c = pd.DataFrame([json.loads(x) for x in open(CACHE)]).drop_duplicates(["cond", "uid"], keep="last")
    x = c[c.cond == "cross"].merge(d[["uid", "part", "y"]], on="uid")
    print("summary with an article from the OTHER part: share accepted (p>=0.5)")
    print(x.assign(acc=x.v >= .5).groupby(["part", "y"]).acc.agg(["size", "mean"]).round(3))
    for p, g in x.groupby("part"):
        print(p, "AUC", round(roc_auc_score(g.y, g.v), 3))
    f = c[c.cond == "foreign"]
    print("3 sentences copied from ANOTHER MAFAT article, as summary: accepted", round((f.v >= .5).mean(), 3), "n", len(f))


if __name__ == "__main__" and sys.argv[1] == "cross":
    cross()
