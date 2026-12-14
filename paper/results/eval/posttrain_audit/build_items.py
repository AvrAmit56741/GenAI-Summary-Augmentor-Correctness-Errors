"""Join confirmed findings to their full article and model summary (finder CSVs) -> candidates.jsonl.
Each candidate: finding_id, model, error_type, article, summary, err_sentence (false_claim, located in the summary),
prefix (summary text before it), source_claim. Corrections are written separately (corrections.csv).
Severity is deliberately not carried over (project rule: no severity analysis)."""
import csv, json, os, re
csv.field_size_limit(10**9)
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
F = json.load(open(os.path.join(REPO, "paper/results/eval/all_models_all_findings_master.json")))
rows = F if isinstance(F, list) else next(v for v in F.values() if isinstance(v, list))
cache, out, miss = {}, [], {"no_file": 0, "no_match": 0}
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip()
for r in rows:
    m = re.search(r"source_file=([^\s;]+\.csv)", str(r.get("notes", "")))
    p = os.path.join(REPO, "thesisdatasets/error_finder", m.group(1)) if m else None
    if not p or not os.path.exists(p):
        miss["no_file"] += 1; continue
    if p not in cache:
        cache[p] = list(csv.DictReader(open(p, encoding="utf-8")))
    fc = norm(r["false_claim"])
    hit = None
    for x in cache[p]:
        if x.get("doc_id") != r["article_id"]:
            continue
        s = norm(x.get("generative_summary", ""))
        if fc and fc in s:
            hit = (x, s); break
    if not hit:
        miss["no_match"] += 1; continue
    x, s = hit
    i = s.index(fc)
    out.append({"finding_id": r["finding_id"], "model": r["model"], "error_type": r["error_type"],
                "article": x["premise"], "summary": s, "prefix": s[:i], "err_sentence": fc,
                "source_claim": r["source_claim"]})
json.dump(out, open(os.path.join(os.path.dirname(__file__), "candidates.json"), "w"), ensure_ascii=False, indent=0)
print(len(rows), "findings ->", len(out), "located in their summary;", miss)
from collections import Counter
print(Counter(o["model"] for o in out).most_common())
