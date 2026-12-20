"""Second wave (DictaLM 2.0 findings located by fuzzy_locate.py).

    python3 merge_dicta2.py merge    -> batches_dicta2/items_raw.json + batches_dicta2/review_packet.json
    python3 merge_dicta2.py apply    -> items_dicta2.json (majority of the 3 reviewers in batches_dicta2/verdicts_{1,2,3}.json)

Each of the 3 reviewers judges EVERY edit (unlike wave 1, where each reviewer took a third). Decision per item:
REJECT if >=2 reviewers reject; else FIX if >=2 reviewers give a fix (the first FIX sentence is used); else OK.
Items with any dissent are listed for a human look. Severity is not used anywhere.
"""
import collections
import json
import sys

D = "batches_dicta2"
C = {str(x["finding_id"]): x for x in json.load(open("fuzzy_candidates_DictaLM_20.json")) if x["accepted"]}


def merge():
    items, skips = [], []
    for k in (1, 2, 3):
        for e in json.load(open(f"{D}/edits_{k}.json")):
            fid = str(e["finding_id"])
            if e.get("skip"):
                skips.append((fid, e.get("reason", "")))
                continue
            x = C[fid]
            s = x["err_sentence"]
            assert s.count(e["old"]) == 1 and e["old"] != e["new"], fid
            items.append({"finding_id": fid, "model": x["model"], "error_type": x["error_type"],
                          "article": x["article"], "prefix": x["prefix"], "source_claim": x["source_claim"],
                          "family": e["family"], "err_sentence": s, "correct_sentence": s.replace(e["old"], e["new"]),
                          "edit": f'{e["old"]} -> {e["new"]}', "note": e.get("note", ""), "source": f"dicta2_batch{k}",
                          "uncertain": int(bool(e.get("uncertain")))})
    assert len({i["finding_id"] for i in items}) == len(items)
    json.dump(items, open(f"{D}/items_raw.json", "w"), ensure_ascii=False, indent=0)
    json.dump(skips, open(f"{D}/skips.json", "w"), ensure_ascii=False, indent=0)
    packet = []
    win = {str(b["finding_id"]): b["article_window"] for k in (1, 2, 3) for b in json.load(open(f"{D}/batch_{k}.json"))}
    for i in items:
        art = win[i["finding_id"]]  # the same article window the writers saw
        packet.append({"finding_id": i["finding_id"], "family": i["family"], "edit": i["edit"],
                       "err_sentence": i["err_sentence"], "correct_sentence": i["correct_sentence"],
                       "source_claim": i["source_claim"], "summary_before": i["prefix"][-400:],
                       "article_window": art})
    json.dump(packet, open(f"{D}/review_packet.json", "w"), ensure_ascii=False, indent=1)
    print(len(items), "edits;", len(skips), "skips;", sum(i["uncertain"] for i in items), "flagged uncertain")
    print(collections.Counter(i["family"] for i in items).most_common())


def apply():
    items = json.load(open(f"{D}/items_raw.json"))
    V = [{str(v["finding_id"]): v for v in json.load(open(f"{D}/verdicts_{k}.json"))} for k in (1, 2, 3)]
    dissent, out = [], []
    for it in items:
        vs = [v.get(it["finding_id"], {"verdict": "MISSING"}) for v in V]
        c = collections.Counter(v["verdict"] for v in vs)
        if c["REJECT"] >= 2:
            verdict = "REJECT"
        elif c["FIX"] >= 2:
            verdict = "FIX"
        else:
            verdict = "OK"
        if len(c) > 1:
            dissent.append((it["finding_id"], dict(c)))
        it["verdict"] = verdict
        it["verify_reason"] = " | ".join(f'{v["verdict"]}: {v.get("reason", "")}' for v in vs)
        if verdict == "FIX":
            fixed = next(v["fixed_sentence"] for v in vs if v["verdict"] == "FIX" and v.get("fixed_sentence"))
            it["correct_sentence_v1"], it["correct_sentence"] = it["correct_sentence"], fixed
        out.append(it)
    json.dump(out, open("items_dicta2.json", "w"), ensure_ascii=False, indent=0)
    c = collections.Counter(i["verdict"] for i in out)
    print("verdicts:", dict(c), "| unanimous:", len(out) - len(dissent), "| with dissent:", len(dissent))
    for d in dissent:
        print("  dissent", d)
    keep = [i for i in out if i["verdict"] != "REJECT" and not i["uncertain"]]
    print("verified set (not rejected, not writer-flagged):", len(keep))


if __name__ == "__main__":
    {"merge": merge, "apply": apply}[sys.argv[1]]()
