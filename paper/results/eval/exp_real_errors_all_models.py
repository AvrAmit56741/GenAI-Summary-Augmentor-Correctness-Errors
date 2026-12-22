"""Binary verifier on the confirmed real errors of the NEWER models (catalog tiers other than historical_pool).

For each of the 75 strictly judged catalog findings, locate the full model summary that contains the false claim
(any CSV here with doc_id + premise + generative_summary), score article + whole summary, and report the share
flagged as unfaithful (P(faithful) < 0.5). The 450 historical-pool findings are the 265 summaries of severity.csv.

    ~/.cache/morphevalheb_env/bin/python3 exp_real_errors_all_models.py  -> real_errors_all_models.csv / .txt
"""
import glob, json, os, re, sys
import pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
norm = lambda x: re.sub(r"\s+", " ", re.sub(r"[*_#`]", "", str(x))).strip()
F = [f for f in json.load(open(os.path.join(HERE, "all_models_all_findings_master.json")))["findings"] if f["run_tier"] != "historical_pool"]
pool = {}
for p in glob.glob(os.path.join(HERE, "*.csv")) + glob.glob(os.path.join(HERE, "..", "..", "..", "thesisdatasets", "error_finder", "*.csv")):
    try: h = pd.read_csv(p, nrows=0).columns
    except Exception: continue
    if not {"doc_id", "premise", "generative_summary"} <= set(h): continue
    d = pd.read_csv(p, usecols=[c for c in ["doc_id", "premise", "generative_summary", "model"] if c in h])
    for r in d.itertuples():
        pool.setdefault(str(r.doc_id), []).append((str(r.premise), str(r.generative_summary), str(getattr(r, "model", "")), os.path.basename(p)))
rows, miss = [], []
for f in F:
    fc = norm(f["false_claim"]); cands = pool.get(str(f["article_id"]), [])
    hit = next((c for c in cands if fc and fc in norm(c[1])), None)
    if hit is None and len(fc) > 25:                      # quoted claim may be shortened: try its first and last 25 chars
        hit = next((c for c in cands if fc[:25] in norm(c[1]) or fc[-25:] in norm(c[1])), None)
    (rows if hit else miss).append((f, hit))
print("findings", len(F), "| summary located", len(rows), "| not located", len(miss), flush=True)
tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
out = []
seen = {}
for f, (art, summ, mdl, src) in rows:
    k = (art[:200], summ)
    if k not in seen:
        enc = tok(art, summ, return_tensors="pt", truncation="only_first", max_length=3072).to(R.device())
        with torch.no_grad(): seen[k] = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
    out.append(dict(finding_id=f["finding_id"], model=f["model"], tier=f["run_tier"], article_id=f["article_id"], confidence=f.get("confidence"),
                    p_faithful=seen[k], summary_words=len(summ.split()), file=src))
d = pd.DataFrame(out); d.to_csv(os.path.join(HERE, "real_errors_all_models.csv"), index=False)
s = d.drop_duplicates(["model", "article_id", "p_faithful"])
L = [f"findings {len(F)} | located {len(d)} | distinct summaries {len(s)} | not located {len(miss)}",
     f"flagged as unfaithful (P(faithful)<0.5): {int((s.p_faithful < 0.5).sum())}/{len(s)} = {(s.p_faithful < 0.5).mean():.1%} | median P(faithful) {s.p_faithful.median():.3f}"]
for m, g in s.groupby("model"): L.append(f"  {m:28s} {int((g.p_faithful < 0.5).sum())}/{len(g)}  median {g.p_faithful.median():.3f}  median words {int(g.summary_words.median())}")
L.append("not located: " + ", ".join(f"{f['finding_id']}({f['model']})" for f, _ in miss))
open(os.path.join(HERE, "real_errors_all_models.txt"), "w").write("\n".join(L) + "\n"); print("\n".join(L))
