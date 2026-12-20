"""Population summary of the root-cause battery (tests pre-registered in PREREGISTRATION.md).

    python3 analyze.py [results_dictalm2.jsonl]
"""
import collections
import json
import math
import os
import sys

from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results_dictalm2.jsonl")
R = [json.loads(l) for l in open(path)]
ok = [r for r in R if "d_full" in r]
print(f"items: {len(R)}  scored: {len(ok)}  failed/skipped: {len(R) - len(ok)}")
for r in R:
    if "d_full" not in r:
        print("  not scored:", r["finding_id"], r.get("error") or r.get("skip"))


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0, c - h), min(1, c + h)


n = len(ok)
print("\nLabel shares (an item can have several):")
cnt = collections.Counter(l.split("-0/")[0] if l.startswith("not-reproduced") else l for r in ok for l in r["labels"])
for lab, k in cnt.most_common():
    lo, hi = wilson(k, n)
    print(f"  {lab:28s} {k:3d}/{n}  {k / n:5.0%}  [{lo:.0%}, {hi:.0%}]")
none = sum(1 for r in ok if not [l for l in r["labels"] if l != "C5-form-cost"])
print(f"  {'(no cause label except C5)':28s} {none:3d}/{n}")

d_full = [r["d_full"] for r in ok]
d_noart = [r["d_noart"] for r in ok]
delta = [r["delta"] for r in ok]
print("\nDecision-point margins (nats; >0 = prefers correct):")
print(f"  d_full  median {sorted(d_full)[n // 2]:+.2f}; prefers error in {sum(x < 0 for x in d_full)}/{n}")
k = sum(x < 0 for x in d_noart)
print(f"  d_noart median {sorted(d_noart)[n // 2]:+.2f}; prior prefers error in {k}/{n}, "
      f"sign test p={stats.binomtest(k, n, 0.5, alternative='greater').pvalue:.3g}")
w = stats.wilcoxon(delta)
print(f"  delta   median {sorted(delta)[n // 2]:+.2f}; article moves toward correct in {sum(x > 0 for x in delta)}/{n}, "
      f"Wilcoxon p={w.pvalue:.3g}")

rep = [r["repro"] for r in ok]
er = sum(x["error"] for x in rep); tot = sum(sum(x.values()) for x in rep)
print(f"\nReproduction from the real prefix: {er}/{tot} samples repeat the error "
      f"({er / tot:.0%}); items never reproducing: {sum(1 for x in rep if x['error'] == 0)}/{n}")

ln = [r["art_tokens"] for r in ok]
pos = [r["evidence_relpos"] for r in ok]
print("\nCovariates vs d_full (Spearman):")
print("  article length  rho=%.2f p=%.3g" % stats.spearmanr(ln, d_full))
print("  evidence relpos rho=%.2f p=%.3g" % stats.spearmanr(pos, d_full))
settle = [r["lens_settle_layer"] for r in ok if r.get("lens_settle_layer")]
print(f"\nLogit lens: final preference settles at layer median {sorted(settle)[len(settle) // 2]} of {len(ok[0]['lens'])}")

print("\nPer item:")
for r in sorted(ok, key=lambda r: r["d_full"]):
    top = r["attr_top_error"][0] if r["attr_top_error"] else None
    tops = f"{top['kind']}#{top['idx']} w={top['w']}{' (evidence)' if top['is_evidence'] else ''}" if top else "-"
    print(f"  {r['finding_id']:>5} {r['family'][:28]:28s} d_full={r['d_full']:+.2f} d_noart={r['d_noart']:+.2f} "
          f"repro={r['repro']['error']}/{sum(r['repro'].values())} top->error: {tops}  {','.join(r['labels'])}")
