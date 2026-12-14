"""Merge pilot corrections + batch edits -> items.json (for scoring) and corrections_for_review.csv (native check).
uncertain=1 marks edits the writers themselves flagged as weakly supported by the source excerpt; the main analysis
excludes them. Severity is not used anywhere."""
import csv, json, collections
c = {str(x["finding_id"]): x for x in json.load(open("candidates.json"))}
items = json.load(open("pilot_items.json"))
for it in items: it.update(uncertain=0, source="pilot")
UNCERTAIN_IDS = {"441", "45"}                       # gender not stated in excerpt; edit contradicts excerpt
UNCERTAIN_OLD = {"קיבל את מלך", "להיעשות"}           # batch 3: unsupported by excerpt / over-reading
skips = []
for k in range(1, 5):
    for e in json.load(open(f"batches/edits_{k}.json")):
        fid = str(e["finding_id"])
        if e.get("skip"):
            skips.append((fid, e.get("reason", ""))); continue
        x = c[fid]; s = x["err_sentence"]
        assert s.count(e["old"]) == 1 and e["old"] != e["new"], fid
        items.append({**{q: x[q] for q in ("finding_id", "model", "error_type", "article", "prefix", "source_claim")},
                      "family": e["family"], "err_sentence": s, "correct_sentence": s.replace(e["old"], e["new"]),
                      "edit": f'{e["old"]} -> {e["new"]}', "note": e.get("note", ""), "source": f"batch{k}",
                      "uncertain": int(fid in UNCERTAIN_IDS or e["old"] in UNCERTAIN_OLD)})
for it in items: it["finding_id"] = str(it["finding_id"])
assert len({i["finding_id"] for i in items}) == len(items)
json.dump(items, open("items.json", "w"), ensure_ascii=False, indent=0)
with open("corrections_for_review.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["finding_id", "model", "family", "edit", "erroneous_sentence", "corrected_sentence",
                "source_excerpt", "flagged_uncertain", "ok? (Y/N + fix)"])
    for i in items:
        w.writerow([i["finding_id"], i["model"], i["family"], i["edit"], i["err_sentence"], i["correct_sentence"],
                    i["source_claim"][:400], i["uncertain"], ""])
print(len(items), "items;", sum(i["uncertain"] for i in items), "flagged uncertain;", len(skips), "skipped")
print(collections.Counter(i["family"] for i in items).most_common())
print(collections.Counter(i["model"] for i in items).most_common())
