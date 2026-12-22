"""G-Eval (Liu et al., EMNLP 2023) consistency baseline on the 4,024-pair benchmark.

Prompt: the released consistency prompt of the G-Eval code, unchanged (geval_con_detailed_prompt.txt, copied from
github.com/nlpyang/geval prompts/summeval/con_detailed.txt): English instructions, Hebrew article and summary, as
for the other cross-lingual LLM baselines here. Sent as the system message with max_tokens=5, as in the release.
Score: probability-weighted sum over the score tokens 1..5 (the paper's Eq. 1), from the top-20 log-probabilities of
the first output token (temperature 0), instead of the release's 20 samples at temperature 2 that approximate the
same quantity. Backbone: openai/gpt-4o-mini via OpenRouter (the backbone of our FineSurE baseline).

    python exp_geval.py smoke 10     -> prints 10 pairs, writes nothing
    python exp_geval.py run          -> geval_raw.jsonl (resumable), then geval_meta_eval.json / geval.txt
    python exp_geval.py analyze
"""
import json, math, os, sys, time
from concurrent.futures import ThreadPoolExecutor
try:
    import truststore; truststore.inject_into_ssl()
except Exception:
    pass
import numpy as np, pandas as pd, requests
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
import exp_finesure as fs
PROMPT = open(os.path.join(HERE, "geval_con_detailed_prompt.txt")).read()
RAW = os.path.join(HERE, "geval_raw.jsonl"); MODEL = "openai/gpt-4o-mini"; NAME = "G-Eval (GPT-4o-mini)"


def score_one(key, premise, hypothesis):
    prompt = PROMPT.replace("{{Document}}", str(premise)).replace("{{Summary}}", str(hypothesis))
    last = None
    for attempt in range(6):
        try:
            r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                              json={"model": MODEL, "messages": [{"role": "system", "content": prompt}], "temperature": 0,
                                    "max_tokens": 5, "logprobs": True, "top_logprobs": 20, "usage": {"include": True},
                                    "provider": {"require_parameters": True}}, timeout=120)
            r.raise_for_status(); j = r.json(); ch = j["choices"][0]
            toks = ch["logprobs"]["content"]
            pos = next(i for i, t in enumerate(toks) if any(x["token"].strip() in "12345" and x["token"].strip() for x in t["top_logprobs"]))
            mass = {}
            for x in toks[pos]["top_logprobs"]:
                s = x["token"].strip()
                if s in ("1", "2", "3", "4", "5"): mass[s] = mass.get(s, 0.0) + math.exp(x["logprob"])
            z = sum(mass.values())
            return {"score": sum(int(k) * v for k, v in mass.items()) / z, "mass": z, "reply": ch["message"]["content"],
                    "cost": (j.get("usage") or {}).get("cost")}
        except Exception as e:  # noqa: BLE001
            last = e; time.sleep(min(2 ** attempt, 30))
    return {"score": None, "error": str(last)[:200], "cost": None}


def smoke(n=10):
    key = fs.get_key(); b = R.load_bench()
    s = pd.concat([b[(b.part == p) & (b.y == y)].sample(max(1, n // 4), random_state=1) for p in b.part.unique() for y in (0, 1)])
    for r in s.itertuples():
        o = score_one(key, r.premise, r.hypothesis); print(r.part, "y=%d" % r.y, o, flush=True)


def run(workers=8):
    key = fs.get_key(); b = R.load_bench()
    done = {json.loads(l)["uid"] for l in open(RAW) if json.loads(l).get("score") is not None} if os.path.exists(RAW) else set()
    todo = b[~b.uid.isin(done)]; print(f"to score {len(todo)} of {len(b)}", flush=True)
    cost, n, t0 = 0.0, 0, time.time()
    def one(r): return {"uid": int(r.uid), "y": int(r.y), **score_one(key, r.premise, r.hypothesis)}
    with open(RAW, "a") as fh, ThreadPoolExecutor(workers) as ex:
        for o in ex.map(one, todo.itertuples()):
            fh.write(json.dumps(o, ensure_ascii=False) + "\n"); fh.flush(); cost += o.get("cost") or 0; n += 1
            if n % 200 == 0: print(f"  {n}/{len(todo)}  ${cost:.2f}  {time.time() - t0:.0f}s", flush=True)
    print(f"done, cost ${cost:.2f}", flush=True); analyze()


def analyze():
    import analyze as A
    g = pd.DataFrame([json.loads(l) for l in open(RAW)]).dropna(subset=["score"]).drop_duplicates("uid", keep="last")
    sc = pd.read_csv(os.path.join(HERE, "scores.csv"))
    d = sc.merge(g[["uid", "score"]].rename(columns={"score": NAME}), on="uid")
    d["group"] = np.where(d.doc_id.notna(), d.doc_id.astype(str), "u" + d.uid.astype(str))
    out, txt = {}, [f"G-Eval scored {len(g)} of {len(sc)} pairs; mean probability mass on 1..5: {g.mass.mean():.3f}; cost ${g.cost.fillna(0).sum():.2f}"]
    for part, x in [("all", d)] + [(p, d[d.part == p]) for p in ("MAFAT-Aug", "mFACT-He")]:
        out[part] = A.evaluate(x.reset_index(drop=True), [A.OURS, NAME])
        for m in (A.OURS, NAME):
            v = out[part][m]; txt.append(f"{part:10s} {m:24s} n={v['n']} AUC {v['auc']:.3f} [{v['auc_ci'][0]:.3f}, {v['auc_ci'][1]:.3f}] tau {v['tau_b']:.3f} BAcc {v['bacc_cv']:.3f} p={v.get('p_vs_ours_holm', '')}")
    json.dump(out, open(os.path.join(HERE, "geval_meta_eval.json"), "w"), indent=1)
    open(os.path.join(HERE, "geval.txt"), "w").write("\n".join(txt) + "\n"); print("\n".join(txt))


if __name__ == "__main__":
    {"smoke": lambda: smoke(int(sys.argv[2]) if len(sys.argv) > 2 else 10), "run": run, "analyze": analyze}[sys.argv[1]]()
