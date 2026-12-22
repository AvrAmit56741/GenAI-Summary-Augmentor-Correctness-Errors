"""Score the 12 newer-model findings (ids 476-487) whose quoted evidence is not stored in the catalog.

Their evidence is recorded in docs/error_finder_instructions_for_hebrew_llm.md section 7c. For each finding we take
every stored summary of that (model, article) and keep those that contain the erroneous word form recorded there.
    ~/.cache/morphevalheb_env/bin/python3 exp_real_errors_unmatched12.py -> real_errors_unmatched12.csv
"""
import glob, json, os, sys
import pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
TOK = {"476": ["קירק"], "477": ["מספר"], "478": ["התגאה"], "479": ["לדודה"], "480": ["חברה"], "481": ["עצום"],
       "482": ["נולדה"], "483": ["עצמה"], "484": ["תפקידה"], "485": ["לתקן"], "486": ["שלוש שקל"], "487": ["למחוץ"]}
KEY = {"GLM-4.7-Flash": "glm", "Ministral-3-14B-Instruct": "ministral", "GPT-5.6-Luna": "luna", "Qwen3-32B-v1.0": "qwen3-32b"}
F = [f for f in json.load(open(os.path.join(HERE, "all_models_all_findings_master.json")))["findings"] if str(f["finding_id"]) in TOK]
for f in F: f["finding_id"] = str(f["finding_id"])
cand = {f["finding_id"]: {} for f in F}
for p in glob.glob(os.path.join(HERE, "current_model_summaries_*.csv")):
    name = os.path.basename(p).lower().replace("_", "-").replace("gpt-5-6", "luna").replace("4-7", "4.7")
    h = pd.read_csv(p, nrows=0).columns
    if not {"doc_id", "premise", "generative_summary"} <= set(h): continue
    d = pd.read_csv(p, usecols=["doc_id", "premise", "generative_summary"])
    for f in F:
        if KEY[f["model"]] not in name: continue
        for r in d[d.doc_id.astype(str) == f["article_id"]].itertuples():
            s = str(r.generative_summary)
            if len(s.split()) > 20: cand[f["finding_id"]][s] = (str(r.premise), os.path.basename(p))
tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric"); out = []
for f in F:
    for s, (art, src) in cand[f["finding_id"]].items():
        has = all(t in s for t in TOK[f["finding_id"]])
        enc = tok(art, s, return_tensors="pt", truncation="only_first", max_length=3072).to(R.device())
        with torch.no_grad(): p = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
        out.append(dict(finding_id=f["finding_id"], model=f["model"], article_id=f["article_id"], has_error_form=has, p_faithful=p, words=len(s.split()), file=src))
d = pd.DataFrame(out); d.to_csv(os.path.join(HERE, "real_errors_unmatched12.csv"), index=False)
print(d.drop(columns="file").round(4).to_string(index=False))
m = d[d.has_error_form]; print("findings with a matching summary:", m.finding_id.nunique(), "| distinct summaries:", m.drop_duplicates(["model", "article_id", "p_faithful"]).shape[0], "| flagged:", int((m.drop_duplicates(["model", "article_id", "p_faithful"]).p_faithful < 0.5).sum()), "| any candidate flagged:", int((d.p_faithful < 0.5).sum()))
