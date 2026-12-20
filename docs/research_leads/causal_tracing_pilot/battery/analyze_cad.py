"""Analysis of the CAD repair test (PREREGISTRATION.md, "v3 amendment").

    ~/.cache/morphevalheb_env/bin/python3 analyze_cad.py [cad_repair_dictalm2.jsonl]
"""
import json
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
R = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cad_repair_dictalm2.jsonl"))]
R = [r for r in R if "error" not in r]
F = [c for l in open(os.path.join(HERE, "controls_fair_dictalm2.jsonl")) for c in json.loads(l).get("controls_fair", [])]
alphas = sorted(R[0]["cad"], key=float) if R else []
print(f"items {len(R)} | alphas {alphas} | samples per setting {sum(R[0]['cad'][alphas[0]][k] for k in ('error', 'correct', 'other')) if R else 0}\n")

print("Decision-point samples: errors / correct / other, summed per class")
print(f"{'class':6s} {'n':>3s} " + " ".join(f"{'a=' + a:>16s}" for a in alphas) + "   Wilcoxon a=0 vs a=max (errors)  items improved/worse")
for c in "ABCDE":
    sub = [r for r in R if r["cls"] == c]
    if not sub:
        continue
    cells = []
    for a in alphas:
        e = sum(r["cad"][a]["error"] for r in sub); k = sum(r["cad"][a]["correct"] for r in sub); o = sum(r["cad"][a]["other"] for r in sub)
        cells.append(f"{e:4d}/{k:4d}/{o:4d}".rjust(16))
    x0 = [r["cad"][alphas[0]]["error"] for r in sub]; x1 = [r["cad"][alphas[-1]]["error"] for r in sub]
    diffs = [b - a for a, b in zip(x0, x1)]
    p = stats.wilcoxon(x0, x1).pvalue if any(diffs) and len(sub) > 1 else float("nan")
    imp = sum(d < 0 for d in diffs); wor = sum(d > 0 for d in diffs)
    print(f"{c:6s} {len(sub):3d} " + " ".join(cells) + f"   p={p:.3g}".ljust(33) + f"{imp}/{wor}")

print("\nFree generation from the summary prefix (secondary): errors / correct / other")
for c in "ABCDE":
    sub = [r for r in R if r["cls"] == c]
    if sub:
        print(f"  {c} " + "  ".join(f"a={a}: " + "/".join(str(sum(r['free'][a][k] for r in sub)) for k in ('error', 'correct', 'other'))
                                    for a in sorted(sub[0]["free"], key=float)))

A = [r for r in R if "remove_sentence" in r]
if A:
    e0 = sum(r["cad"][alphas[0]]["error"] for r in A); e1 = sum(r["remove_sentence"]["error"] for r in A)
    k1 = sum(r["remove_sentence"]["correct"] for r in A)
    print(f"\nClass A, misleading sentence removed (n={len(A)}): errors {e0} -> {e1}, correct after removal {k1}")
    for r in A:
        print(f"  #{r['finding_id']} errors {r['cad'][alphas[0]]['error']} -> {r['remove_sentence']['error']}  "
              f"(correct {r['remove_sentence']['correct']})  removed w={r['remove_sentence']['w']}: {r['remove_sentence']['sentence'][:70]}")

print("\nCollateral on fair controls (arithmetic at the decision token: d_full + a*delta < 0)")
for a in alphas:
    fl = sum(c["d_full"] + float(a) * c["delta"] < 0 for c in F)
    print(f"  a={a}: {fl}/{len(F)} ({fl / len(F):.0%}) controls prefer the rival")

print("\nPer item (decision point, errors per setting):")
for r in sorted(R, key=lambda r: (r["cls"], r["finding_id"])):
    print(f"  {r['cls']} #{r['finding_id']:>4} {r['family'][:26]:26s} d_full={r['d_full']:+.2f} delta={r['delta']:+.2f}  "
          + " ".join(f"a={a}:{r['cad'][a]['error']}/{r['cad'][a]['correct']}" for a in alphas)
          + (f"  removed:{r['remove_sentence']['error']}/{r['remove_sentence']['correct']}" if "remove_sentence" in r else ""))
