"""Build the human-annotation package for real LLM summaries (gap A1).

200 summaries, judged blind by two native Hebrew speakers:
  68  newer-model summaries in which the LLM judges found an error (all that are stored)
  60  older-model summaries with LLM-found errors (random, from the 265 of severity.csv)
  72  newer-model summaries from the same generation runs with NO catalog finding (balanced over models)
Annotators see only the article and the summary, in random order. The key (model, LLM findings, verifier score) is
written to a separate file that annotators must not open.

    ~/.cache/morphevalheb_env/bin/python3 build_package.py     -> items.csv, sheet_annotator_A.csv, sheet_annotator_B.csv, key_DO_NOT_SHARE.csv
"""
import glob, json, os, random, re
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); EV = os.path.abspath(os.path.join(HERE, "..", "..", "..", "paper", "results", "eval"))
norm = lambda x: re.sub(r"\s+", " ", re.sub(r"[*_#`]", "", str(x))).strip(); rng = random.Random(0)
F = pd.DataFrame(json.load(open(os.path.join(EV, "all_models_all_findings_master.json")))["findings"]); F["article_id"] = F.article_id.astype(str)
new = F[F.run_tier != "historical_pool"]
# pool of newer-model summaries: every current_model_summaries_*.csv
pool = []
for p in sorted(glob.glob(os.path.join(EV, "current_model_summaries_*.csv"))):
    h = pd.read_csv(p, nrows=0).columns
    if not {"doc_id", "premise", "generative_summary"} <= set(h): continue
    d = pd.read_csv(p, usecols=[c for c in ["doc_id", "premise", "generative_summary", "model"] if c in h]).dropna(subset=["generative_summary", "premise"])
    d["file"] = os.path.basename(p); pool.append(d)
pool = pd.concat(pool); pool["doc_id"] = pool.doc_id.astype(str); pool = pool[pool.generative_summary.map(lambda s: len(str(s).split()) >= 30)]
pool["model"] = pool.model.fillna(pool.file.str.extract(r"current_model_summaries_(.+?)_(?:targeted|restricted|longform|new50|next50|mafat6|hesum|lengthcorrected)")[0])
canon = lambda m: re.sub(r"[^a-z0-9]", "", str(m).lower().split("/")[-1].replace("us.anthropic.", "").replace("-v1:0", "").replace("-20251001", ""))
pool["m"] = pool.model.map(canon)
# flagged newer summaries: the ones located by the scoring scripts
loc = pd.concat([pd.read_csv(os.path.join(EV, "real_errors_all_models.csv"))[["finding_id", "model", "article_id", "p_faithful", "file"]],
                 pd.read_csv(os.path.join(EV, "real_errors_unmatched12.csv")).query("chosen == True")[["finding_id", "model", "article_id", "p_faithful", "file"]]])
loc["article_id"] = loc.article_id.astype(str); rows = []
for (mdl, art, f), g in loc.groupby(["model", "article_id", "file"]):
    c = pool[(pool.file == f) & (pool.doc_id == art)]
    if not len(c): c = pd.read_csv(os.path.join(EV, f)) if os.path.exists(os.path.join(EV, f)) else c; c = c[c.doc_id.astype(str) == art] if len(c) else c
    if not len(c): continue
    r = c.iloc[0]; rows.append(dict(group="newer_flagged", model=mdl, doc_id=art, premise=r.premise, summary=r.generative_summary,
                                    finding_ids=";".join(map(str, sorted(g.finding_id))), verifier_p_faithful=float(g.p_faithful.iloc[0])))
flag = pd.DataFrame(rows).drop_duplicates(["model", "doc_id"])
# older flagged
sev = pd.read_csv(os.path.join(EV, "severity.csv")).sample(60, random_state=0)
old = pd.DataFrame(dict(group="older_flagged", model="older pool (5 models)", doc_id=sev.doc_id.astype(str), premise=sev.premise, summary=sev.generative_summary,
                        finding_ids="", verifier_p_faithful=1 - sev.unfaithful_prob.astype(float)))
# unflagged newer: same models, articles with no catalog finding for that model
bad = {(canon(m), a) for m, a in zip(new.model, new.article_id)}; badart = set(new.article_id)
un = pool[~pool.doc_id.isin(badart)].drop_duplicates(["m", "doc_id"]); per = max(1, 72 // un.m.nunique()); pick = []
for m, g in un.groupby("m"): pick.append(g.sample(min(per, len(g)), random_state=0))
un = pd.concat(pick); extra = 72 - len(un)
if extra > 0: un = pd.concat([un, pool[~pool.doc_id.isin(badart) & ~pool.index.isin(un.index)].drop_duplicates(["m", "doc_id"]).sample(extra, random_state=1)])
un = un.head(72); unf = pd.DataFrame(dict(group="newer_unflagged", model=un.model, doc_id=un.doc_id, premise=un.premise, summary=un.generative_summary, finding_ids="", verifier_p_faithful=float("nan")))
allr = pd.concat([flag, old, unf]).sample(frac=1, random_state=0).reset_index(drop=True); allr.insert(0, "item_id", [f"S{i + 1:03d}" for i in range(len(allr))])
allr["summary"] = allr.summary.map(lambda s: str(s).strip()); allr["premise"] = allr.premise.map(lambda s: str(s).strip())
enc = dict(index=False, encoding="utf-8-sig")
allr[["item_id", "premise", "summary"]].rename(columns={"premise": "article"}).to_csv(os.path.join(HERE, "items.csv"), **enc)
sheet = allr[["item_id", "premise", "summary"]].rename(columns={"premise": "article"})
for c in ["faithful (yes/no)", "n_errors", "error_1_summary_text", "error_1_article_evidence", "error_1_type (A-H)", "error_2_summary_text", "error_2_article_evidence", "error_2_type (A-H)", "more_errors (free text)", "confidence (1-3)", "comments"]: sheet[c] = ""
for a in "AB": sheet.to_csv(os.path.join(HERE, f"sheet_annotator_{a}.csv"), **enc)
allr.drop(columns=["premise", "summary"]).assign(summary_words=allr.summary.map(lambda s: len(s.split())), article_words=allr.premise.map(lambda s: len(s.split()))).to_csv(os.path.join(HERE, "key_DO_NOT_SHARE.csv"), **enc)
print(len(allr), allr.group.value_counts().to_dict()); print(allr.groupby(["group", "model"]).size().to_string())
print("median words: article", int(allr.premise.map(lambda s: len(s.split())).median()), "summary", int(allr.summary.map(lambda s: len(s.split())).median()))
