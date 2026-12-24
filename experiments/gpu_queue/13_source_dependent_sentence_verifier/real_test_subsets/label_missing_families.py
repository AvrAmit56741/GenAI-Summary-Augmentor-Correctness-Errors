"""Family labels for the recorded errors that exp_family_gap.py did not label (the ten newer LLMs and unmatched older ones).
Same labeler (GPT-5.4-mini), same system prompt and family list; the input fields come from the findings catalog.
    python label_missing_families.py   -> family_labels_extra.jsonl (finding_id, family); resumable; needs OPENROUTER_API_KEY"""
import json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
sys.path.insert(0, os.path.join(ROOT, "paper/results/eval"))
import exp_family_gap as g
OUT = os.path.join(HERE, "family_labels_extra.jsonl")
need = pd.read_csv(os.path.join(HERE, "subsets.csv")); need = set(need[need.family_llm.isna() | (need.family_llm == "")].finding_id)
done = {json.loads(l)["finding_id"] for l in open(OUT)} if os.path.exists(OUT) else set()
F = [f for f in json.load(open(os.path.join(ROOT, "paper/results/eval/all_models_all_findings_master.json")))["findings"] if f["finding_id"] in need - done]
key = g.fs.get_key()
for f in F:
    r = {"row_id": f["finding_id"], "correctness_error_name": f["error_type"], "correctness_error_reasoning": f.get("mrl_feature", ""),
         "evidence_from_summary": f["false_claim"], "evidence_from_source_article": f["source_claim"]}
    o = g.classify_one(key, r)
    if o["family"] != "ERROR":
        open(OUT, "a").write(json.dumps({"finding_id": f["finding_id"], "family": o["family"]}, ensure_ascii=False) + "\n")
print("labelled", len(F), "| file has", sum(1 for _ in open(OUT)))
