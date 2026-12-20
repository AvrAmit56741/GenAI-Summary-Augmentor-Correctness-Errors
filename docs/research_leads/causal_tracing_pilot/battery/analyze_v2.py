"""Errors vs controls (PREREGISTRATION.md v2). Shares of errors alone are descriptive; the comparisons are the result.

    ~/.cache/morphevalheb_env/bin/python3 analyze_v2.py [results_v2_dictalm2.jsonl]
"""
import collections
import json
import math
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_v2_dictalm2.jsonl"))]
MORPH = {"construct_state_confusion", "directional_preposition_swap", "hebrew_root_pattern_confusion",
         "morphological_connective_confusion", "noun_gender_swap", "verb_gender_swap", "pronoun_reference_errors",
         "sentence_negation", "specificity_shift_errors", "verb_tense_swap", "verb_template_agency_reversal",
         "evidentiality_source_attribution_collapse", "homographic_gender_errors"}

scored = [r for r in R if "d_full" in r]
bad = [r for r in R if "d_full" not in r]
suspect = [r for r in scored if "SUSPECT-ITEM" in r["labels"]]
E = [r for r in scored if "SUSPECT-ITEM" not in r["labels"]]
C = [c for r in E for c in r.get("controls", [])]
FAIR = sys.argv[2] if len(sys.argv) > 2 else None
if FAIR:  # v2b: fair controls (competing form also in the article) replace the v2 controls
    fc = {x["finding_id"]: x.get("controls_fair", []) for x in map(json.loads, open(FAIR))}
    E = [r for r in E if r["finding_id"] in fc]
    C = [c for r in E for c in fc[r["finding_id"]]]
    print(f"FAIR CONTROLS from {os.path.basename(FAIR)}: {len(C)} controls on {sum(bool(fc[r['finding_id']]) for r in E)} items; "
          f"related_form {sum(c.get('related_form', False) for c in C)}")
print(f"items {len(R)} | scored {len(scored)} | failed {len(bad)} | suspect items (reported apart) {len(suspect)}"
      f" | errors analysed {len(E)} ({sum(r['family'] in MORPH for r in E)} morphological) | controls {len(C)}")
print("rebuild check failed: errors", sum(not r.get("rebuild_ok") for r in E), "controls", sum(not c.get("rebuild_ok") for c in C))


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, c - h), min(1, c + h)


def has(r, prefix):
    return any(l.startswith(prefix) for l in r["labels"])


def compare(name, pred, errs=E, ctrls=C):
    ke, ne = sum(map(pred, errs)), len(errs)
    kc, nc = sum(map(pred, ctrls)), len(ctrls)
    p = stats.fisher_exact([[ke, ne - ke], [kc, nc - kc]]).pvalue if ne and nc else float("nan")
    le, he = wilson(ke, ne); lc, hc = wilson(kc, nc)
    print(f"  {name:38s} errors {ke:2d}/{ne} {ke / max(ne, 1):4.0%} [{le:.0%},{he:.0%}]   "
          f"controls {kc:2d}/{nc} {kc / max(nc, 1):4.0%} [{lc:.0%},{hc:.0%}]   Fisher p={p:.3g}")


print("\nPrimary comparisons (pre-registered):")
compare("C2 prior favours the wrong/alt form", lambda r: r["d_noart"] < -0.5)
compare("C3a article pushes toward wrong/alt", lambda r: r["delta"] < -0.5)
compare("C3b a non-support unit pushes wrong", lambda r: r.get("rebuild_ok") and has(r, "C3b"))
compare("C1 article barely moves the choice", lambda r: abs(r["delta"]) < 0.5)
compare("NEAR-TIE |d_full|<0.5", lambda r: abs(r["d_full"]) < 0.5)
for nm, key in (("d_noart", "d_noart"), ("delta", "delta")):
    e = [r[key] for r in E]; c = [x[key] for x in C]
    if e and c:
        print(f"  median {nm:8s} errors {np.median(e):+.2f}  controls {np.median(c):+.2f}  "
              f"Mann-Whitney p={stats.mannwhitneyu(e, c).pvalue:.3g}")

print("\nErrors only (descriptive):")
cnt = collections.Counter(l.split("(")[0].split("-0/")[0] for r in E for l in r["labels"])
for lab, k in cnt.most_common():
    print(f"  {lab:30s} {k:2d}/{len(E)}")
carrier = sum(any(u["carrier"] and u["w"] < -0.5 for u in r["top_to_error"]) for r in E if r.get("rebuild_ok"))
print(f"  wrong word copied from another article sentence (C3b carrier): {carrier}/{len(E)}")
rep = [r["repro"] for r in E]
er, tot = sum(x["error"] for x in rep), sum(sum(x.values()) for x in rep)
print(f"  reproduction from the real prefix: {er}/{tot} samples ({er / max(tot, 1):.0%}); never reproduced: "
      f"{sum(x['error'] == 0 for x in rep)}/{len(E)}")
print(f"  correct form needs more tokens: {sum(r['ntok_edit_correct'] > r['ntok_edit_error'] for r in E)}/{len(E)}")
settle = [r["lens_settle_layer"] for r in E if r.get("lens_settle_layer")]
if settle:
    print(f"  logit lens settles at layer median {int(np.median(settle))} of {len(E[0]['lens'])}")

for grp, sub in (("morphological", [r for r in E if r["family"] in MORPH]),
                 ("entity/content", [r for r in E if r["family"] not in MORPH])):
    print(f"\nSubgroup: {grp} errors (n={len(sub)}) vs all controls")
    compare("C2 prior favours wrong", lambda r: r["d_noart"] < -0.5, sub)
    compare("C3a article pushes wrong", lambda r: r["delta"] < -0.5, sub)

if FAIR:
    rel = [c for c in C if c.get("related_form")]
    print(f"\nSecondary (v2b): errors vs related-form fair controls (n={len(rel)})")
    compare("C2 prior favours wrong", lambda r: r["d_noart"] < -0.5, E, rel)
    compare("C3a article pushes wrong", lambda r: r["delta"] < -0.5, E, rel)
    ein = [r for r in E if r.get("n_carrier", 0) > 0]
    print(f"Secondary (v2b): errors whose wrong form is in the article (n={len(ein)}) vs all fair controls")
    compare("C2 prior favours wrong", lambda r: r["d_noart"] < -0.5, ein)
    compare("C3a article pushes wrong", lambda r: r["delta"] < -0.5, ein)

print("\nPer item:")
for r in sorted(scored, key=lambda r: r["delta"]):
    top = next((u for u in r["top_to_error"] if u["kind"] == "art"), None)
    t = f"art#{top['idx']} w={top['w']}{' carrier' if top['carrier'] else ''}{' support' if top['support'] else ''}" if top else "-"
    print(f"  {r['finding_id']:>4} {r['family'][:26]:26s} d_full={r['d_full']:+.2f} d_noart={r['d_noart']:+.2f} "
          f"delta={r['delta']:+.2f} repro={r['repro']['error']}/{sum(r['repro'].values())} top->wrong {t} | {','.join(r['labels'])}")
for r in bad:
    print("  FAILED", r["finding_id"], r.get("error") or r.get("skip"))
