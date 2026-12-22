"""Store the texts of the real erroneous summaries in one file, so any verifier can be scored on them.

Older five models: the 265 summaries of severity.csv. Newer ten models: the summaries located by
exp_real_errors_all_models.py (quoted false claim found in a stored summary) and exp_real_errors_unmatched12.py
(summaries of that model and article that contain the recorded erroneous word form). No model is run.
    python build_real_error_summaries.py -> real_error_summaries.csv (group, model, doc_id, premise, summary, finding_ids)
"""
import glob, json, os, re
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
norm = lambda x: re.sub(r"\s+", " ", re.sub(r"[*_#`]", "", str(x))).strip()
ALL = json.load(open(os.path.join(HERE, "all_models_all_findings_master.json")))["findings"]
rows = {}
def add(f, art, summ):
    k = (f["model"], str(f["article_id"]), summ)
    rows.setdefault(k, dict(group="newer", model=f["model"], doc_id=str(f["article_id"]), premise=art, summary=summ, finding_ids=[]))["finding_ids"].append(str(f["finding_id"]))
# 1. findings whose quoted false claim is found in a stored summary
pool = {}
for p in glob.glob(os.path.join(HERE, "*.csv")) + glob.glob(os.path.join(HERE, "..", "..", "..", "thesisdatasets", "error_finder", "*.csv")):
    if os.path.basename(p) == "real_error_summaries.csv": continue
    try: h = pd.read_csv(p, nrows=0).columns
    except Exception: continue
    if not {"doc_id", "premise", "generative_summary"} <= set(h): continue
    for r in pd.read_csv(p, usecols=["doc_id", "premise", "generative_summary"]).itertuples():
        pool.setdefault(str(r.doc_id), []).append((str(r.premise), str(r.generative_summary)))
for f in [f for f in ALL if f["run_tier"] != "historical_pool"]:
    fc = norm(f["false_claim"]); cands = pool.get(str(f["article_id"]), [])
    hit = next((c for c in cands if fc and fc in norm(c[1])), None)
    if hit is None and len(fc) > 25: hit = next((c for c in cands if fc[:25] in norm(c[1]) or fc[-25:] in norm(c[1])), None)
    if hit: add(f, *hit)
# 2. the twelve findings recorded by erroneous word form
TOK = {"476": ["קירק"], "477": ["מספר"], "478": ["התגאה"], "479": ["לדודה"], "480": ["חברה"], "481": ["עצום"],
       "482": ["נולדה"], "483": ["עצמה"], "484": ["תפקידה"], "485": ["לתקן"], "486": ["שלוש שקל"], "487": ["למחוץ"]}
KEY = {"GLM-4.7-Flash": "glm", "Ministral-3-14B-Instruct": "ministral", "GPT-5.6-Luna": "luna", "Qwen3-32B-v1.0": "qwen3-32b"}
for p in glob.glob(os.path.join(HERE, "current_model_summaries_*.csv")):
    name = os.path.basename(p).lower().replace("_", "-").replace("gpt-5-6", "luna").replace("4-7", "4.7")
    h = pd.read_csv(p, nrows=0).columns
    if not {"doc_id", "premise", "generative_summary"} <= set(h): continue
    d = pd.read_csv(p, usecols=["doc_id", "premise", "generative_summary"])
    for f in [f for f in ALL if str(f["finding_id"]) in TOK]:
        if KEY[f["model"]] not in name: continue
        for r in d[d.doc_id.astype(str) == str(f["article_id"])].itertuples():
            s = str(r.generative_summary)
            if len(s.split()) > 20 and all(t in s for t in TOK[str(f["finding_id"])]): add(f, str(r.premise), s)
# keep, per finding, the summary that was scored for the paper (real_errors_all_models_complete.csv: one per finding)
ref = pd.read_csv(os.path.join(HERE, "real_errors_all_models_complete.csv")); ref = dict(zip(ref.finding_id.astype(str), ref.summary_words))
for k in list(rows):
    r = rows[k]; r["finding_ids"] = [i for i in r["finding_ids"] if ref.get(i) == len(r["summary"].split())]
    if not r["finding_ids"]: del rows[k]
new = pd.DataFrame(rows.values()); new["finding_ids"] = new.finding_ids.map(lambda x: ";".join(sorted(set(x))))
old = pd.read_csv(os.path.join(HERE, "severity.csv")).rename(columns={"generative_summary": "summary"})
old = old.assign(group="older", model="older pool (5 models)", finding_ids="")[["group", "model", "doc_id", "premise", "summary", "finding_ids"]]
out = pd.concat([old, new], ignore_index=True); out.to_csv(os.path.join(HERE, "real_error_summaries.csv"), index=False)
print(out.group.value_counts().to_dict(), "| newer findings covered:", len({i for x in new.finding_ids for i in x.split(";")}))
