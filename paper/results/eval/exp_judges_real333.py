"""Summary-level LLM judges on the 333 real LLM summaries with errors (real_error_summaries.csv), and on the 209
original faithful references of the Injected part as the false-alarm control. Same prompt (v2) as the zero-shot
judge of the benchmark; score 1-5, a summary is flagged when the score is 3 or lower.

    python exp_judges_real333.py <openrouter model id> <tag>   -> judges_real333_<tag>.jsonl, judges_real333_<tag>.txt
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import exp_zeroshot_judge as Z, run_eval as R
Z.MODEL, TAG = sys.argv[1], sys.argv[2]; KEY = os.environ["OPENROUTER_API_KEY"]; N = int(os.environ.get("LIMIT", 0))
OUT = os.path.join(HERE, f"judges_real333_{TAG}.jsonl")
real = pd.read_csv(os.path.join(HERE, "real_error_summaries.csv"))
b = R.load_bench(); ctrl = b[(b.part == "MAFAT-Aug") & (b.y == 1) & b.method.isna()]   # the 209 original references
items = [dict(id=f"real_{i}", set="real_error", group=r.group, model=r.model, premise=r.premise, summary=r.summary) for i, r in enumerate(real.itertuples())]
items += [dict(id=f"ctrl_{r.uid}", set="faithful_reference", group="", model="", premise=r.premise, summary=r.hypothesis) for r in ctrl.itertuples()]
if N: items = items[:N] + items[-N:]
done = {json.loads(l)["id"] for l in open(OUT)} if os.path.exists(OUT) else set()
def work(it):
    try: r = Z.score_one(KEY, it["premise"], it["summary"], variant="v2")
    except Exception as e: return None
    return dict(id=it["id"], set=it["set"], group=it["group"], model=it["model"], raw_score=r["raw_score"], cost=r["cost"])
with ThreadPoolExecutor(6) as ex, open(OUT, "a") as f:
    for k, r in enumerate(ex.map(work, [it for it in items if it["id"] not in done])):
        if r: f.write(json.dumps(r) + "\n"); f.flush()
        if k % 50 == 0: print(k, flush=True)
d = pd.DataFrame([json.loads(l) for l in open(OUT)]).drop_duplicates("id"); d = d[d.raw_score.notna()]
lines = [f"judge {Z.MODEL}; cost ${d.cost.fillna(0).sum():.2f}; control = {len(ctrl)} faithful references"]
for name, g in [("real erroneous, all", d[d.set == "real_error"]), ("real erroneous, older five", d[(d.set == "real_error") & (d.group == "older")]),
                ("real erroneous, newer ten", d[(d.set == "real_error") & (d.group != "older")]), ("faithful references", d[d.set == "faithful_reference"])]:
    if len(g): lines.append(f"{name}: n={len(g)} flagged(score<=3) {100 * (g.raw_score <= 3).mean():.1f}%  score<=4 {100 * (g.raw_score <= 4).mean():.1f}%  mean {g.raw_score.mean():.2f}")
open(os.path.join(HERE, f"judges_real333_{TAG}.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
