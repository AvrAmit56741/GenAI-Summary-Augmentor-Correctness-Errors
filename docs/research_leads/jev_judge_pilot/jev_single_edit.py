"""Jev on the one-wrong-word test (same items as paper/results/eval/exp_single_edit_baselines.py).

For each unit: faithful reference summary (gold), the same summary with ONE minimal word edit (single), and the
Injected multi-error summary of the same article (multi). Flag rule = the other metrics' protocol: threshold is
the 5th percentile of Jev's gold scores (5% false alarms).

    ~/.cache/morphevalheb_env/bin/python jev_single_edit.py run N   -> jev_single_edit.jsonl (first N units, chunks of 20)
    ~/.cache/morphevalheb_env/bin/python jev_single_edit.py analyze -> jev_single_edit_summary.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EVAL = os.path.join(HERE, "..", "..", "..", "paper", "results", "eval")
sys.path.insert(0, HERE)
sys.path.insert(0, EVAL)
OUT = os.path.join(HERE, "jev_single_edit.jsonl")
VERS = ["gold", "single", "multi"]


def run(n, chunk=20):
    import pilot
    from exp_single_edit_baselines import items
    it = items().head(n)
    done = {(j["unit_id"], j["version"]) for j in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    buf = []
    for k, r in enumerate(it.itertuples()):
        for v in VERS:
            hyp = getattr(r, v)
            if (r.unit_id, v) in done or not isinstance(hyp, str):
                continue
            for attempt in range(3):
                resp = pilot._call(r.premise, hyp)
                if resp.status_code == 200:
                    break
            j = resp.json() if resp.status_code == 200 else {}
            noul = j.get("answers", {}).get("faithful", {}).get("noul")
            if noul is None:
                print(f"  unit {r.unit_id} {v}: status {resp.status_code} {resp.text[:200]}", flush=True)
                continue
            buf.append({"unit_id": int(r.unit_id), "kind": r.kind, "doc_id": r.doc_id, "version": v, "noul": noul,
                        "model": j.get("model"), "cost": j.get("usage", {}).get("cost")})
        if (k + 1) % chunk == 0 or k + 1 == len(it):
            with open(OUT, "a") as f:
                for b in buf:
                    f.write(json.dumps(b, ensure_ascii=False) + "\n")
            buf = []
            print(f"  {k + 1}/{len(it)} units", flush=True)
            analyze()


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def analyze():
    from sklearn.metrics import roc_auc_score
    d = pd.DataFrame([json.loads(x) for x in open(OUT)]).drop_duplicates(["unit_id", "version"], keep="last")
    p = d.pivot(index="unit_id", columns="version", values="noul").dropna(subset=["gold", "single"])
    thr = np.quantile(p.gold, .05)
    rows = []
    for v in ["single", "multi"]:
        x = p[v].dropna()
        k = int((x < thr).sum())
        lo, hi = wilson(k, len(x))
        rows.append({"metric": "Jev", "version": v, "n": len(x), "flagged": k / len(x), "ci_lo": lo, "ci_hi": hi})
    t = pd.DataFrame(rows)
    t["auc_gold_vs_single"] = roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(p))], np.r_[p.gold, p.single])
    t["single_below_gold"] = (p.single < p.gold).mean()
    t["single_equal_gold"] = (p.single == p.gold).mean()
    t["threshold"] = thr
    t["cost_usd"] = d.cost.sum()
    t.to_csv(os.path.join(HERE, "jev_single_edit_summary.csv"), index=False)
    print(t.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 20)
    else:
        analyze()
