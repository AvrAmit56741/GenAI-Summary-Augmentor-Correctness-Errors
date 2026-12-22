"""G-Eval prompt on a stronger backbone (gap P4): openai/gpt-5.4-mini, the backbone of our zero-shot judge.

GPT-5.4-mini exposes neither token log-probabilities nor n>1 samples through OpenRouter (checked 2026-12-22), so
G-Eval's probability weighting cannot be computed. Score = the integer rating 1..5 at temperature 0 (reasoning
disabled), prompt unchanged (geval_con_detailed_prompt.txt) but sent as the user message (as a system-only message the
model asks for the inputs). All 4,024 benchmark pairs; GPT-4o-mini G-Eval scores (exp_geval.py) alongside.

    python exp_geval_strong.py smoke | run     -> geval_strong_raw.jsonl, geval_strong.txt
"""
import json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
try:
    import truststore; truststore.inject_into_ssl()
except Exception:
    pass
import numpy as np, pandas as pd, requests
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R, exp_finesure as fs
PROMPT = open(os.path.join(HERE, "geval_con_detailed_prompt.txt")).read(); RAW = os.path.join(HERE, "geval_strong_raw.jsonl"); MODEL = "openai/gpt-5.4-mini"
def one(key, r):
    p = PROMPT.replace("{{Document}}", str(r.premise)).replace("{{Summary}}", str(r.hypothesis)); last = None
    for a in range(6):
        try:
            x = requests.post("https://openrouter.ai/api/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                              json={"model": MODEL, "messages": [{"role": "user", "content": p}], "temperature": 0, "max_tokens": 16,
                                    "reasoning": {"enabled": False}, "usage": {"include": True}}, timeout=120)
            x.raise_for_status(); j = x.json(); t = j["choices"][0]["message"]["content"] or ""; m = re.search(r"[1-5]", t)
            return {"uid": int(r.uid), "y": int(r.y), "part": r.part, "score": int(m.group()) if m else None, "reply": t[:60], "cost": (j.get("usage") or {}).get("cost")}
        except Exception as e:  # noqa: BLE001
            last = e; time.sleep(min(2 ** a, 30))
    return {"uid": int(r.uid), "y": int(r.y), "part": r.part, "score": None, "error": str(last)[:150], "cost": None}
def sample():
    return R.load_bench()                                        # all 4,024 pairs (the smoke test put the cost near $5)
def run(n=None):
    key = fs.get_key(); s = sample(); s = s.groupby(["part", "y"]).head(n) if n else s
    done = {json.loads(l)["uid"] for l in open(RAW) if json.loads(l).get("score") is not None} if os.path.exists(RAW) and not n else set()
    todo = s[~s.uid.isin(done)]; print("to score", len(todo), flush=True); cost = 0
    with ThreadPoolExecutor(8) as ex:
        fh = open(RAW, "a") if not n else None
        for o in ex.map(lambda r: one(key, r), todo.itertuples()):
            cost += o.get("cost") or 0
            if fh: fh.write(json.dumps(o, ensure_ascii=False) + "\n"); fh.flush()
            else: print(o)
    print(f"cost ${cost:.2f}", flush=True)
    if not n: analyze()
def analyze():
    d = pd.DataFrame([json.loads(l) for l in open(RAW)]).dropna(subset=["score"]).drop_duplicates("uid", keep="last")
    g = pd.DataFrame([json.loads(l) for l in open(os.path.join(HERE, "geval_raw.jsonl"))]).drop_duplicates("uid", keep="last").set_index("uid").score
    sc = pd.read_csv(os.path.join(HERE, "scores.csv"), usecols=["uid", "MorphEvalHeb"]).set_index("uid").MorphEvalHeb
    d["g4o"] = d.uid.map(g); d["ours"] = d.uid.map(sc); out = [f"G-Eval prompt on {MODEL}: {len(d)} pairs scored, cost ${d.cost.fillna(0).sum():.2f}; integer rating (no token probabilities available)"]
    for part in ("MAFAT-Aug", "mFACT-He"):
        x = d[d.part == part]
        out.append(f"{part:10s} n={len(x)}  GPT-5.4-mini rating AUC {roc_auc_score(x.y, x.score):.3f} | GPT-4o-mini G-Eval (probability-weighted) {roc_auc_score(x.y, x.g4o):.3f} | GPT-4o-mini rounded to integer {roc_auc_score(x.y, x.g4o.round()):.3f} | MorphEvalHeb {roc_auc_score(x.y, x.ours):.3f}"
                   f" | rating distribution faithful {x[x.y == 1].score.value_counts().sort_index().to_dict()} unfaithful {x[x.y == 0].score.value_counts().sort_index().to_dict()}")
    open(os.path.join(HERE, "geval_strong.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
if __name__ == "__main__":
    {"smoke": lambda: run(2), "run": run, "analyze": analyze}[sys.argv[1]]()
