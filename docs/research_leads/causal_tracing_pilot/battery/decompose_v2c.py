"""Per-error decomposition by intervention (PREREGISTRATION.md, "v2c amendment"). No control comparison: each error is
classified by its own two measurements, which does not depend on how errors were selected.

    ~/.cache/morphevalheb_env/bin/python3 decompose_v2c.py
"""
import collections
import json
import os

MORPH = {"construct_state_confusion", "directional_preposition_swap", "hebrew_root_pattern_confusion",
         "morphological_connective_confusion", "noun_gender_swap", "verb_gender_swap", "pronoun_reference_errors",
         "sentence_negation", "specificity_shift_errors", "verb_tense_swap", "verb_template_agency_reversal",
         "evidentiality_source_attribution_collapse", "homographic_gender_errors"}  # same set as analyze_v2.py

HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(os.path.join(HERE, "results_v2_dictalm2.jsonl"))]
E = [r for r in R if "SUSPECT-ITEM" not in r["labels"]]
T = 0.5


def cls(r):
    p, d = r["d_noart"], r["delta"]
    if p > T:
        return "A article-induced: prior right, article flips it to wrong"
    if p < -T and d < -T:
        return "B prior wrong, article makes it worse"
    if p < -T and abs(d) <= T:
        return "C prior wrong, article has no effect"
    if p < -T and d > T:
        return "D prior wrong, article helps but not enough"
    return "E prior undecided (|d_noart| <= 0.5)"


rows = collections.defaultdict(list)
for r in E:
    rows[cls(r)].append(r)
print(f"errors {len(E)} (morphological {sum(r['family'] in MORPH for r in E)})\n")
print(f"{'class':58s} {'all':>4} {'morph':>6} {'entity':>7}  repro(error samples)")
for k in sorted(rows):
    v = rows[k]
    m = sum(r["family"] in MORPH for r in v)
    rep = sum(r["repro"]["error"] for r in v); tot = sum(sum(r["repro"].values()) for r in v)
    print(f"{k:58s} {len(v):4d} {m:6d} {len(v) - m:7d}  {rep}/{tot} ({rep / max(tot, 1):.0%})  ids {','.join(r['finding_id'] for r in v)}")
