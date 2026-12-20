"""Locate catalog false claims in the model's own summary when the finder's quote is not verbatim
(leading/trailing '...', small wording or punctuation differences, quote spanning a sentence boundary).

For each finding the exact-match step (build_items.py) missed:
  1. find its finder CSV row (source_file= note, same doc_id);
  2. split the claim on '...' / ellipses into fragments, normalise (whitespace, quotes, niqqud-free);
  3. score every summary sentence and every pair of adjacent sentences by character-4-gram containment of the
     claim (share of the claim's 4-grams found in the window) and by difflib ratio;
  4. accept the best window if containment >= 0.6 (and report the score); err_sentence is the MODEL's text,
     prefix is the summary text before it.

    python3 fuzzy_locate.py ["DictaLM 2.0"]   -> fuzzy_candidates_<model>.json + a printed report
"""
import csv
import difflib
import json
import os
import re
import sys
from collections import Counter

csv.field_size_limit(10 ** 9)
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../../../.."))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "DictaLM 2.0"
THRESH = 0.6

F = json.load(open(os.path.join(REPO, "paper/results/eval/all_models_all_findings_master.json")))["findings"]
done = {str(x["finding_id"]) for x in json.load(open(os.path.join(HERE, "candidates.json")))}


def norm(s):
    s = re.sub(r"[֑-ׇ]", "", str(s))           # niqqud / cantillation
    s = s.replace("״", '"').replace("׳", "'").replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", s).strip()


def grams(s, n=4):
    return [s[i:i + n] for i in range(max(0, len(s) - n + 1))]


def containment(claim, window):
    g = grams(claim)
    if not g:
        return 0.0
    w = set(grams(window))
    return sum(x in w for x in g) / len(g)


def sentences(text):
    # keep offsets so the prefix is exact model text
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?:])\s+|\n+", text):
        if m.start() > start:
            out.append((start, m.start()))
        start = m.end()
    if start < len(text):
        out.append((start, len(text)))
    return out


cache, res, stat = {}, [], Counter()
for r in F:
    if r["model"] != MODEL or str(r["finding_id"]) in done:
        continue
    m = re.search(r"source_file=([^\s;]+\.csv)", str(r.get("notes", "")))
    p = os.path.join(REPO, "thesisdatasets/error_finder", m.group(1)) if m else None
    if not p or not os.path.exists(p):
        stat["no_file"] += 1
        continue
    if p not in cache:
        cache[p] = list(csv.DictReader(open(p, encoding="utf-8")))
    rows = [x for x in cache[p] if x.get("doc_id") == r["article_id"]]
    if not rows:
        stat["no_row"] += 1
        continue
    raw = norm(re.sub(r"\.{3,}|…", " ", r["false_claim"]))
    # the finder sometimes wraps the model's words in its own comment: try every quoted span too
    claims = [raw.strip(" .,\"'")] + [q.strip(" .,") for q in re.findall(r'"([^"]{12,})"', raw)]
    best = None
    for x in rows:
        summ = x.get("generative_summary", "")
        sents = sentences(summ)
        wins = [(a, b) for a, b in sents] + [(sents[i][0], sents[i + 1][1]) for i in range(len(sents) - 1)]
        for a, b in wins:
            w = norm(summ[a:b])
            for claim in claims:
                c = containment(claim, w)
                # prefer the shorter window at equal containment
                key = (round(c, 3), -len(w))
                if best is None or key > best[0]:
                    best = (key, x, a, b, c, difflib.SequenceMatcher(None, claim, w).ratio())
    if best is None:
        stat["empty_summary"] += 1
        continue
    _, x, a, b, c, ratio = best
    summ = x["generative_summary"]
    ok = c >= THRESH
    stat["located" if ok else "below_threshold"] += 1
    res.append({"finding_id": r["finding_id"], "model": r["model"], "error_type": r["error_type"],
                "article": x["premise"], "summary": summ, "prefix": summ[:a], "err_sentence": summ[a:b],
                "source_claim": r["source_claim"], "false_claim_finder": r["false_claim"],
                "match_containment": round(c, 3), "match_ratio": round(ratio, 3), "accepted": ok})

out = os.path.join(HERE, f"fuzzy_candidates_{MODEL.replace(' ', '_').replace('.', '')}.json")
json.dump(res, open(out, "w"), ensure_ascii=False, indent=0)
print(MODEL, "previously unlocated:", sum(stat.values()), dict(stat))
cs = sorted(x["match_containment"] for x in res)
print("containment quantiles:", [cs[int(q * (len(cs) - 1))] for q in (0, .1, .25, .5, .75, 1)] if cs else None)
print("->", out)
