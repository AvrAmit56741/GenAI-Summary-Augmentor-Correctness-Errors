"""Analyze the post-training audit (scores.jsonl): per checkpoint, how often the correct form is preferred; per
stage, paired change in margin (sign test), flips; equal-length pairs and per-token margin as length controls;
MLX bf16 vs torch parity. Items flagged uncertain are excluded. No severity anywhere."""
import json, math, statistics as st, collections
import os
_SET = os.environ.get("AUDIT_SET", "verified")      # verified: drop REJECT and writer-flagged; all_ok: drop REJECT only
unc = {i["finding_id"] for i in json.load(open("items.json"))
       if i.get("verdict") == "REJECT" or (_SET == "verified" and i["uncertain"])}
R = collections.defaultdict(dict)
for l in open("scores.jsonl"):
    r = json.loads(l)
    if r["finding_id"] not in unc:
        R[(r["model"], r["ctx"])][r["finding_id"]] = r
sign_p = lambda k, n: min(1, 2 * sum(math.comb(n, j) for j in range(0, min(k, n - k) + 1)) / 2 ** n)
ids = sorted(R[("dicta3-1.7b-base", "plain")])
print("n items", len(ids))
ORDER = ["qwen3-1.7b-base", "qwen3-1.7b", "dicta3-1.7b-base", "dicta3-1.7b-instruct", "dicta3-1.7b-thinking",
         "dicta3-instruct-mlx-bf16", "dicta3-instruct-mlx-8bit", "dicta3-instruct-mlx-4bit"]
for ctx in ("plain", "chat"):
    print(f"\n=== context: {ctx}")
    for m in ORDER:
        if (m, ctx) in R:
            v = [R[(m, ctx)][k]["margin"] for k in ids]
            vt = [R[(m, ctx)][k]["margin_per_tok"] for k in ids]
            print(f"{m:26s} prefers correct {sum(x > 0 for x in v):3d}/{len(v)} (per-token {sum(x > 0 for x in vt)})  median {st.median(v):+.2f}")
    for a, b, lab in [("qwen3-1.7b-base", "dicta3-1.7b-base", "Hebrew continued pretraining"),
                      ("qwen3-1.7b-base", "qwen3-1.7b", "Qwen post-training"),
                      ("dicta3-1.7b-base", "dicta3-1.7b-instruct", "DictaLM instruction tuning"),
                      ("dicta3-1.7b-instruct", "dicta3-1.7b-thinking", "DictaLM reasoning training"),
                      ("dicta3-instruct-mlx-bf16", "dicta3-instruct-mlx-8bit", "8-bit quantization"),
                      ("dicta3-instruct-mlx-bf16", "dicta3-instruct-mlx-4bit", "4-bit quantization")]:
        A, B = R.get((a, ctx)), R.get((b, ctx))
        if not A or not B:
            continue
        d = [B[k]["margin"] - A[k]["margin"] for k in ids]; w = sum(x < 0 for x in d)
        eq = [k for k in ids if A[k]["ntok_correct"] == A[k]["ntok_error"]]
        de = [B[k]["margin"] - A[k]["margin"] for k in eq]; we = sum(x < 0 for x in de)
        cw = sum(A[k]["margin"] > 0 >= B[k]["margin"] for k in ids); wc = sum(A[k]["margin"] <= 0 < B[k]["margin"] for k in ids)
        print(f"  {lab:30s} worse {w}/{len(d)} p={sign_p(w, len(d)):.3f} median {st.median(d):+.2f} mean|d| {st.mean(map(abs, d)):.2f} "
              f"| equal-length worse {we}/{len(de)} p={sign_p(we, len(de)):.3f} | flips c->w {cw}, w->c {wc}")
# parity
for ctx in ("plain", "chat"):
    a, b = R[("dicta3-1.7b-instruct", ctx)], R[("dicta3-instruct-mlx-bf16", ctx)]
    diff = [abs(a[k]["margin"] - b[k]["margin"]) for k in ids]
    print(f"parity torch fp32 vs MLX bf16 ({ctx}): median |diff| {st.median(diff):.3f}, max {max(diff):.3f}, same sign {sum((a[k]['margin'] > 0) == (b[k]['margin'] > 0) for k in ids)}/{len(ids)}")
# errors already preferred by base models
for m in ("qwen3-1.7b-base", "dicta3-1.7b-base"):
    v = R[(m, "plain")]
    print(f"{m}: prefers the ERROR in {sum(v[k]['margin'] <= 0 for k in ids)}/{len(ids)}")
both = [k for k in ids if R[("qwen3-1.7b-base", "plain")][k]["margin"] <= 0 and R[("dicta3-1.7b-base", "plain")][k]["margin"] <= 0]
print("both base models prefer the error:", len(both))
# per family (plain), families with n>=4
fam = collections.defaultdict(list)
for k in ids: fam[R[("dicta3-1.7b-base", "plain")][k]["family"]].append(k)
print("\nper family: share preferring correct (plain)")
print(f"{'family':32s} n  " + " ".join(f"{m.split('-')[0][:5]}{m.split('-')[-1][:6]:>7s}" for m in ORDER))
for f, ks in sorted(fam.items(), key=lambda x: -len(x[1])):
    if len(ks) >= 4:
        print(f"{f:32s} {len(ks):2d} " + " ".join(f"{sum(R[(m, 'plain')][k]['margin'] > 0 for k in ks) / len(ks):12.2f}" for m in ORDER))
