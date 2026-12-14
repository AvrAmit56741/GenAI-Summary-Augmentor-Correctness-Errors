"""Figure for the post-training audit. (a) share of 90 real errors where each checkpoint prefers the correct form
(95% Wilson CI); (b) per stage, share of items whose margin improves, with flips. Plain context, uncertain excluded."""
import json, math, collections
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
import os
_SET = os.environ.get("AUDIT_SET", "verified")      # verified: drop REJECT and writer-flagged; all_ok: drop REJECT only
unc = {i["finding_id"] for i in json.load(open("items.json"))
       if i.get("verdict") == "REJECT" or (_SET == "verified" and i["uncertain"])}
R = collections.defaultdict(dict)
for l in open("scores.jsonl"):
    r = json.loads(l)
    if r["ctx"] == "plain" and r["finding_id"] not in unc:
        R[r["model"]][r["finding_id"]] = r["margin"]
ids = sorted(R["dicta3-1.7b-base"]); n = len(ids)
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, p - (c - h), (c + h) - p
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#7f7f7f"
ckpts = [("qwen3-1.7b-base", "Qwen3 base", GREY), ("qwen3-1.7b", "Qwen3 chat", GREY),
         ("dicta3-1.7b-base", "DictaLM-3 base", BLUE), ("dicta3-1.7b-instruct", "DictaLM-3 instruct", BLUE),
         ("dicta3-1.7b-thinking", "DictaLM-3 thinking", BLUE),
         ("dicta3-instruct-mlx-bf16", "instruct bf16 (MLX)", ORANGE), ("dicta3-instruct-mlx-8bit", "instruct 8-bit", ORANGE),
         ("dicta3-instruct-mlx-4bit", "instruct 4-bit", ORANGE)]
stages = [("qwen3-1.7b-base", "dicta3-1.7b-base", "Hebrew cont. pretraining"),
          ("qwen3-1.7b-base", "qwen3-1.7b", "Qwen post-training"),
          ("dicta3-1.7b-base", "dicta3-1.7b-instruct", "DictaLM instruction tuning"),
          ("dicta3-1.7b-instruct", "dicta3-1.7b-thinking", "DictaLM reasoning training"),
          ("dicta3-instruct-mlx-bf16", "dicta3-instruct-mlx-8bit", "8-bit quantization"),
          ("dicta3-instruct-mlx-bf16", "dicta3-instruct-mlx-4bit", "4-bit quantization")]
sign_p = lambda k, n: min(1, 2 * sum(math.comb(n, j) for j in range(0, min(k, n - k) + 1)) / 2 ** n)
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.1], "wspace": 0.95})
for y, (m, lab, col) in enumerate(ckpts):
    k = sum(R[m][i] > 0 for i in ids); p, lo, hi = wilson(k, n)
    a.errorbar(p, y, xerr=[[lo], [hi]], fmt="o", color=col, ms=4, capsize=2, lw=1)
    a.text(p + hi + 0.015, y, f"{k}/{n}", va="center", fontsize=7, color=col)
a.set_yticks(range(len(ckpts)), [c[1] for c in ckpts]); a.invert_yaxis()
a.axvline(0.5, color="#bbbbbb", lw=0.8, ls="--"); a.set_xlim(0.35, 0.9)
a.set_xlabel("Share of errors where the model\nprefers the correct form (95% CI)")
a.set_title("(a) Preference per checkpoint", loc="left", fontsize=8.5)
for y, (x0, x1, lab) in enumerate(stages):
    d = [R[x1][i] - R[x0][i] for i in ids]; up = sum(v > 0 for v in d); p, lo, hi = wilson(up, n)
    cw = sum(R[x0][i] > 0 >= R[x1][i] for i in ids); wc = sum(R[x0][i] <= 0 < R[x1][i] for i in ids)
    pv = sign_p(n - up, n); col = BLUE if y == 0 else (ORANGE if y >= 4 else GREY)
    b.errorbar(p, y, xerr=[[lo], [hi]], fmt="s", color=col, ms=4, capsize=2, lw=1)
    b.text(0.82, y, f"p={pv:.2f}   +{wc}/−{cw}", va="center", fontsize=7, color="#333333")
b.set_yticks(range(len(stages)), [s[2] for s in stages]); b.invert_yaxis()
b.axvline(0.5, color="#bbbbbb", lw=0.8, ls="--"); b.set_xlim(0.3, 0.8)
b.set_xlabel("Share of errors whose margin improves\nafter the stage (95% CI)")
b.set_title("(b) Effect of each stage", loc="left", fontsize=8.5)
b.text(0.82, -0.9, "sign test   flips", fontsize=6.5, color="#666666")
for ext in ("pdf", "png"):
    fig.savefig(f"fig_posttrain_audit.{ext}", bbox_inches="tight", dpi=220)
print("ok")
