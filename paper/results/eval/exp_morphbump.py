"""MorphBUMP table (novelty round 3, lead 2): typed single-edit sensitivity with a faithful-rewrite control.

Builds on exp_single_edit_baselines.py (203 one-wrong-word units over 64 MAFAT articles). Per article:
  gold     faithful reference summary (as in the earlier test)
  multi    an Injected corrupted summary (many errors)
  k2, k4   gold with 2 / 4 one-word edits of the same article (distinct sentences), when available
Per unit:
  single   gold with ONE wrong word (the earlier test)

Metrics: MorphEvalHeb, FactCG, SummaC-ZS (local, MPS) and the zero-shot GPT-5.4-mini judge (v2 prompt, OpenRouter).
Jev scores for gold/single/multi on the first 140 units are merged from the earlier Jev run.
Threshold per metric = 5th percentile of its gold scores (5% false alarms on gold).
False-alarm control: at the same threshold, the share of the benchmark's 430 faithful rewrites (back-translation /
paraphrase, MAFAT-Aug) that each metric flags, from the full-benchmark scores (scores.csv, zeroshot_v2_raw.jsonl);
the 209 original references are reported alongside as a consistency check.

    python exp_morphbump.py build            -> cache/morphbump_texts.jsonl
    python exp_morphbump.py local            -> cache/morphbump_scores.jsonl (MorphEvalHeb, FactCG, SummaC-ZS)
    python exp_morphbump.py llm [n]          -> same cache, zero-shot judge (n = smoke-test size)
    python exp_morphbump.py analyze          -> morphbump_summary.csv, morphbump_by_kind.csv, morphbump.json
"""
import hashlib
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TEXTS = os.path.join(HERE, "cache", "morphbump_texts.jsonl")
SCORES = os.path.join(HERE, "cache", "morphbump_scores.jsonl")
OLD = os.path.join(HERE, "cache", "single_edit_baselines.jsonl")
JEV = os.path.join(R.REPO, "docs/research_leads/jev_judge_pilot/jev_single_edit.jsonl")
LOCAL = ["MorphEvalHeb", "FactCG", "SummaC-ZS"]
LLM = "ZeroShot-GPT-5.4-mini"


def h(prem, hyp):
    return hashlib.sha1((prem + "\x00" + hyp).encode()).hexdigest()


def build(seed=0):
    import exp_single_edit_baselines as E
    it = E.items()
    w = pd.read_csv(os.path.join(HERE, "layers_words_sample.csv")).drop_duplicates("unit_id").set_index("unit_id")
    pj = {j["unit_id"]: j for j in map(json.loads, open(os.path.join(HERE, "cache", "patching.jsonl")))}
    b = R.load_bench()
    m = b[(b.part == "MAFAT-Aug") & (b.y == 1)]
    rows = []
    for doc, g in it.groupby("doc_id", sort=False):
        prem, gold = g.premise.iloc[0], g.gold.iloc[0]
        base = {"doc_id": doc, "premise": prem}
        rows.append({**base, "version": "gold", "unit_id": -1, "kind": "", "text": gold})
        rows.append({**base, "version": "multi", "unit_id": -1, "kind": "", "text": g.multi.iloc[0]})
        for r in g.itertuples():
            rows.append({**base, "version": "single", "unit_id": int(r.unit_id), "kind": r.kind, "text": r.single})
        # k-edit summaries: distinct gold sentences, applied sequentially
        cand = [(int(u), w.gold_sent[u], pj[u]["minimal_sent"]) for u in g.unit_id]
        random.Random(seed).shuffle(cand)
        seen, uniq = set(), []
        for u, gs, ms in cand:
            if gs not in seen:
                seen.add(gs); uniq.append((u, gs, ms))
        for k in (2, 4):
            if len(uniq) >= k:
                t = gold
                for _, gs, ms in uniq[:k]:
                    assert gs in t
                    t = t.replace(gs, ms, 1)
                rows.append({**base, "version": f"k{k}", "unit_id": -1, "kind": "", "text": t})
    with open(TEXTS, "w") as f:
        for r in rows:
            r["h"] = h(r["premise"], r["text"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    d = pd.DataFrame(rows)
    print(d.version.value_counts().to_string(), "\nunique texts", d.drop_duplicates(["premise", "text"]).shape[0])


def texts():
    return pd.DataFrame([json.loads(l) for l in open(TEXTS)])


def done_keys():
    if not os.path.exists(SCORES):
        return set()
    return {(j["metric"], j["h"]) for j in map(json.loads, open(SCORES))}


def prefill():
    """Reuse the earlier run's local scores (same premise + text) instead of recomputing."""
    import exp_single_edit_baselines as E
    it = E.items().set_index("unit_id")
    have = done_keys()
    n = 0
    with open(SCORES, "a") as f:
        for j in map(json.loads, open(OLD)):
            r = it.loc[j["unit_id"]]
            key = h(r.premise, r[j["version"]])
            if (j["metric"], key) not in have:
                f.write(json.dumps({"metric": j["metric"], "h": key, "v": j["v"]}) + "\n")
                have.add((j["metric"], key)); n += 1
    print("prefilled", n)


def local():
    prefill()
    from exp_multisource import Scorers
    t = texts().drop_duplicates("h")
    have = done_keys()
    todo = [(m, r) for r in t.itertuples() for m in LOCAL if (m, r.h) not in have]
    print(f"local to score: {len(todo)}", flush=True)
    if not todo:
        return
    f = Scorers()
    t0 = time.time()
    with open(SCORES, "a") as fh:
        for i, (m, r) in enumerate(todo, 1):
            fh.write(json.dumps({"metric": m, "h": r.h, "v": f(m, r.premise, r.text)}) + "\n")
            fh.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(todo)} {(time.time() - t0) / i:.1f}s/score", flush=True)


def llm(n=None):
    import exp_finesure as fs
    import exp_zeroshot_judge as Z
    t = texts().drop_duplicates("h")
    have = done_keys()
    todo = [r for r in t.itertuples() if (LLM, r.h) not in have]
    if n:
        todo = todo[:int(n)]
    print(f"llm to score: {len(todo)}", flush=True)
    key = fs.get_key()

    def one(r):
        res = Z.score_one(key, r.premise, r.text, variant="v2")
        return {"metric": LLM, "h": r.h, "v": res["score"], "raw": res["raw_score"], "cost": res["cost"],
                "reply": res["reply"]}
    cost = 0
    with open(SCORES, "a") as fh, ThreadPoolExecutor(8) as ex:
        for out in ex.map(one, todo):
            fh.write(json.dumps(out, ensure_ascii=False) + "\n"); fh.flush()
            cost += out["cost"] or 0
    print(f"done, cost ${cost:.3f}")


def auc(pos, neg):
    """P(score of faithful > score of corrupted), ties count half."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float(((pos > neg).mean() + 0.5 * (pos == neg).mean()))


def analyze():
    from exp_multisource import wilson
    t = texts()
    s = pd.DataFrame([json.loads(l) for l in open(SCORES)]).dropna(subset=["v"]).drop_duplicates(["metric", "h"], keep="last")
    d = t.merge(s[["metric", "h", "v"]], on="h")
    if os.path.exists(JEV):   # Jev: earlier run, gold/single/multi on the first 140 units only
        jv = pd.DataFrame([json.loads(l) for l in open(JEV)])
        jv = jv.assign(v=jv.noul)   # noul = P(faithful): gold 0.57, multi 0.06
        units = t[t.version == "single"].set_index("unit_id")
        add = []
        for r in jv.itertuples():
            if r.version == "single" and r.unit_id in units.index:
                add.append({**units.loc[r.unit_id].to_dict(), "unit_id": r.unit_id, "metric": "Jev", "v": r.v})
            elif r.version in ("gold", "multi"):
                q = t[(t.doc_id == r.doc_id) & (t.version == r.version)]
                if len(q):
                    add.append({**q.iloc[0].to_dict(), "metric": "Jev", "v": r.v})
        d = pd.concat([d, pd.DataFrame(add).drop_duplicates(["metric", "h"])], ignore_index=True)
    sc = pd.read_csv(os.path.join(HERE, "scores.csv"))
    sc = sc[(sc.part == "MAFAT-Aug") & (sc.y == 1)]
    zs = pd.DataFrame([json.loads(l) for l in open(os.path.join(HERE, "zeroshot_v2_raw.jsonl"))]).set_index("uid").score
    sc[LLM] = sc.uid.map(zs)
    rows, kinds = [], []
    for met, g in d.groupby("metric"):
        gold = g[g.version == "gold"].v
        thr = np.quantile(gold, 0.05)
        for name, mask in [("rewrite (benchmark)", sc.method.notna()), ("original (benchmark)", sc.method.isna())]:
            x = sc.loc[mask, met].dropna()
            k = int((x < thr).sum())
            lo, hi = wilson(k, len(x))
            rows.append({"metric": met, "version": name, "n": len(x), "threshold": thr, "flagged": k / len(x),
                         "ci_lo": lo, "ci_hi": hi, "auc_vs_gold": np.nan})
        for ver in ["gold", "single", "k2", "k4", "multi"]:
            x = g[g.version == ver]
            if not len(x):
                continue
            k = int((x.v < thr).sum())
            lo, hi = wilson(k, len(x))
            rows.append({"metric": met, "version": ver, "n": len(x), "threshold": thr, "flagged": k / len(x),
                         "ci_lo": lo, "ci_hi": hi,
                         "auc_vs_gold": auc(gold, x.v) if ver != "gold" else np.nan})
        sg = g[g.version == "single"]
        for kind, x in sg.groupby("kind"):
            kinds.append({"metric": met, "kind": kind, "n": len(x), "flagged": int((x.v < thr).sum()),
                          "share": (x.v < thr).mean()})
    T = pd.DataFrame(rows)
    K = pd.DataFrame(kinds)
    T.to_csv(os.path.join(HERE, "morphbump_summary.csv"), index=False)
    K.to_csv(os.path.join(HERE, "morphbump_by_kind.csv"), index=False)
    json.dump({"summary": T.to_dict("records"), "by_kind": K.to_dict("records")},
              open(os.path.join(HERE, "morphbump.json"), "w"), indent=1, default=float)
    pd.set_option("display.width", 200)
    print(T.pivot_table(index="metric", columns="version", values="flagged").round(3)
          [["gold", "original (benchmark)", "rewrite (benchmark)", "single", "k2", "k4", "multi"]].to_string())
    print("\nAUC vs gold:\n", T.pivot_table(index="metric", columns="version", values="auc_vs_gold").round(3).to_string())
    print("\nn:\n", T.pivot_table(index="metric", columns="version", values="n").to_string())
    print("\nsingle flagged by kind:\n", K.pivot_table(index="kind", columns="metric", values="share").round(2).to_string())


if __name__ == "__main__":
    {"build": build, "local": local, "llm": llm, "analyze": analyze}[sys.argv[1]](*sys.argv[2:])
