"""Apply the independent second review (verify/verdicts_*.json) to items.json: FIX replaces correct_sentence,
REJECT marks the item excluded. Writes items.json (with a `verdict` field), verify/fixed_items.json (items whose
correction changed, to re-score) and drops their old rows from scores.jsonl (backup kept as scores_prefix.jsonl)."""
import json, shutil
V = {str(v["finding_id"]): v for k in (1, 2, 3) for v in json.load(open(f"verify/verdicts_{k}.json"))}
items = json.load(open("items.json"))
fixed = []
for it in items:
    v = V[it["finding_id"]]
    it["verdict"] = v["verdict"]; it["verify_reason"] = v["reason"]
    if v["verdict"] == "FIX" and it["correct_sentence"] != v["fixed_sentence"]:
        it["correct_sentence_v1"] = it["correct_sentence"]; it["correct_sentence"] = v["fixed_sentence"]
        fixed.append(it)
json.dump(items, open("items.json", "w"), ensure_ascii=False, indent=0)
json.dump(fixed, open("verify/fixed_items.json", "w"), ensure_ascii=False, indent=0)
ids = {i["finding_id"] for i in fixed}
shutil.copy("scores.jsonl", "verify/scores_prefix.jsonl")
rows = [l for l in open("scores.jsonl") if json.loads(l)["finding_id"] not in ids]
open("scores.jsonl", "w").writelines(rows)
print("fixed", sorted(ids), "rows kept", len(rows))
