"""Post-training audit figures (appendix).

fig_posttrain_explainer: (a) the minimal-pair test on one real error (#47) with its actual
log-probabilities; (b) the margin of two real errors (#47, #227) at every checkpoint, with the
per-checkpoint count over the 84 verified errors underneath.
fig_posttrain_audit: (a) share preferring the correct form per checkpoint (Wilson 95% CI);
(b) per stage, share of errors whose margin improves, sign test and flips.

Reads paper/results/eval/posttrain_audit/{items.json,scores.jsonl}; plain context; verified set
(drops reviewer-rejected and writer-flagged uncertain items).
    ~/.cache/morphevalheb_env/bin/python paper/figures_src/charts/make_posttrain_audit.py
"""
import json
import math
from collections import defaultdict

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from paper_figstyle import BLUE, COL, DARK, EVAL, GREEN, LIGHT, NEUTRAL, TEXT, VERMILLION, ORANGE, save, wilson

D = EVAL / "posttrain_audit"
CKPTS = [("qwen3-1.7b-base", "Qwen3\nbase"), ("qwen3-1.7b", "Qwen3\nchat"),
         ("dicta3-1.7b-base", "DictaLM-3\nbase"), ("dicta3-1.7b-instruct", "DictaLM-3\ninstruct"),
         ("dicta3-1.7b-thinking", "DictaLM-3\nthinking"),
         ("dicta3-instruct-mlx-bf16", "instruct\nbf16"), ("dicta3-instruct-mlx-8bit", "instruct\n8-bit"),
         ("dicta3-instruct-mlx-4bit", "instruct\n4-bit")]
STAGES = [("qwen3-1.7b-base", "dicta3-1.7b-base", "Hebrew cont. pretraining"),
          ("qwen3-1.7b-base", "qwen3-1.7b", "Qwen3 post-training"),
          ("dicta3-1.7b-base", "dicta3-1.7b-instruct", "DictaLM-3 instruction tuning"),
          ("dicta3-1.7b-instruct", "dicta3-1.7b-thinking", "DictaLM-3 reasoning training"),
          ("dicta3-instruct-mlx-bf16", "dicta3-instruct-mlx-8bit", "8-bit quantization"),
          ("dicta3-instruct-mlx-bf16", "dicta3-instruct-mlx-4bit", "4-bit quantization")]


def load():
    items = {i["finding_id"]: i for i in json.load(open(D / "items.json"))}
    keep = {f for f, i in items.items() if i.get("verdict") != "REJECT" and not i["uncertain"]}
    S = defaultdict(dict)
    for line in open(D / "scores.jsonl"):
        r = json.loads(line)
        if r["ctx"] == "plain" and r["finding_id"] in keep:
            S[r["finding_id"]][r["model"]] = r
    return items, S


def sign_p(k, n):
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(k, n - k) + 1)) / 2 ** n)


def fm(v, d=2):
    """Signed number with a typographic minus."""
    return f"{v:+.{d}f}".replace("-", "\u2212")


# order for the explainer: each stage is a step between neighbouring points
EXPL = [("qwen3-1.7b", "chat"), ("qwen3-1.7b-base", "base"), ("dicta3-1.7b-base", "base"),
        ("dicta3-1.7b-instruct", "instruct"), ("dicta3-1.7b-thinking", "thinking"),
        ("dicta3-instruct-mlx-bf16", "bf16"), ("dicta3-instruct-mlx-8bit", "8-bit"),
        ("dicta3-instruct-mlx-4bit", "4-bit")]
STEPS = [(0, 1, "post-\ntraining"), (1, 2, "Hebrew\npretraining"), (2, 3, "instruction\ntuning"),
         (3, 4, "reasoning\ntraining")]


def explainer(items, S):
    ids = sorted(S)
    n = len(ids)
    fig = plt.figure(figsize=(TEXT, 2.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.3])
    # (a) the test on #47, DictaLM-3 base
    a = fig.add_subplot(gs[0])
    a.set_axis_off(); a.set_xlim(0, 1); a.set_ylim(0, 1)
    a.set_title("(a) The test on one real error (#47, DictaLM-3 base)", loc="left")
    r = S["47"]["dicta3-1.7b-base"]
    box = dict(boxstyle="round,pad=0.3", lw=0.6)
    a.text(0.0, 0.93, "context: article + summary so far (\u2026the strike will also hit Teva\u2026)",
           ha="left", va="center", fontsize=6.8, color=DARK, bbox=dict(**box, fc="#F4F4F4", ec=LIGHT))
    a.text(0.0, 0.81, "next sentence, two versions:", ha="left", va="center", fontsize=6.8, color=DARK)
    rows = [(0.70, "corrected", "ויתקיימו הפגנות ומשמרות מחאה ברחבי הארץ.",
             "\u2018and protests and vigils will be held across the country\u2019", r["lp_correct"], BLUE, "-"),
            (0.44, "as generated (error)", "ותתקיימו הפגנות ומשמרות מחאה ברחבי הארץ.",
             "verb in the 2nd person plural (\u2018you will be held\u2019)", r["lp_error"], VERMILLION, "--")]
    for y, lab, sent, gloss, lp, col, ls in rows:
        a.text(0.04, y, lab, ha="left", va="center", fontsize=7, color=col, fontweight="bold")
        a.text(0.96, y, f"log P = {fm(lp)}", ha="right", va="center", fontsize=7, color=col, fontweight="bold")
        a.text(0.5, y - 0.085, sent, ha="center", va="center", fontsize=7.5,
               bbox=dict(**box, fc="white", ec=col, ls=ls))
        a.text(0.5, y - 0.165, gloss, ha="center", va="center", fontsize=6.5, style="italic", color=DARK)
    a.text(0.5, 0.15, f"margin = {fm(r['lp_correct'])} \u2212 ({fm(r['lp_error'])}) = {fm(r['margin'])}",
           ha="center", va="center", fontsize=7.5, fontweight="bold", bbox=dict(**box, fc="#EAF2F8", ec=BLUE))
    a.text(0.5, 0.03, "margin > 0: the model prefers the corrected sentence", ha="center",
           va="center", fontsize=6.8, color=DARK)
    # (b) the same margin at every checkpoint, two examples
    b = fig.add_subplot(gs[1])
    xs = list(range(len(EXPL)))
    ex = [("47", "#47, the verb form in (a)", BLUE, "o", "-"),
          ("227", "#227, \u2018the cake\u2019 for \u2018the cream\u2019 is frozen", VERMILLION, "s", "--")]
    for fid, lab, col, mk, ls in ex:
        ys = [S[fid][m]["margin"] for m, _ in EXPL]
        for seg in ([0, 1, 2, 3, 4], [3, 5], [5, 6], [5, 7]):
            b.plot(seg, [ys[j] for j in seg], color=col, ls=ls, lw=0.8, alpha=0.55)
        b.plot(xs, ys, mk, color=col, ms=4, label=lab, ls="none")
        other = [S[o][m]["margin"] for m, _ in EXPL for o in ("47", "227") if o != fid]
        for x, y in zip(xs, ys):
            up = y > 0 if abs(y - other[x]) > 1.2 else y > other[x]
            b.text(x, y + (0.45 if up else -0.45), fm(y, 1), ha="center", va="bottom" if up else "top",
                   fontsize=6.3, color=col)
    b.axhline(0, color=NEUTRAL, lw=0.7, ls=(0, (2, 2)))
    for x in (1.5, 4.5):
        b.axvline(x, color=LIGHT, lw=0.6)
    for x0, x1, lab in [(0, 1, "Qwen3 1.7B"), (2, 4, "DictaLM-3 1.7B"), (5, 7, "DictaLM-3 instruct, MLX")]:
        b.text((x0 + x1) / 2, 6.6, lab, ha="center", va="bottom", fontsize=6.8, color=DARK, fontweight="bold")
    for x0, x1, lab in STEPS:
        b.text((x0 + x1) / 2, -8.4, lab, ha="center", va="center", fontsize=5.8, color=NEUTRAL,
               linespacing=0.95, bbox=dict(fc="white", ec="none", pad=0.5), zorder=3)
    b.text(7.45, 0.3, "prefers correct \u2191", ha="right", va="bottom", fontsize=6.3, color=NEUTRAL)
    b.text(7.45, -0.3, "prefers the error \u2193", ha="right", va="top", fontsize=6.3, color=NEUTRAL)
    b.set_xticks(xs, [c[1] for c in EXPL], fontsize=6.8)
    b.set_xlim(-0.5, 7.5); b.set_ylim(-9.3, 6.4)
    b.set_ylabel("margin (nats)")
    b.set_title("(b) The margin at every checkpoint", loc="left", pad=12)
    b.legend(loc="upper right", bbox_to_anchor=(1.0, 0.52), fontsize=6.5, handlelength=1.0, borderaxespad=0.1)
    cnt = [sum(S[i][m]["margin"] > 0 for i in ids) for m, _ in EXPL]
    for x, k in zip(xs, cnt):
        b.annotate(f"{k}/{n}", (x, 0), xycoords=("data", "axes fraction"), xytext=(0, -13),
                   textcoords="offset points", ha="center", va="top", fontsize=6.5, color=DARK)
    b.annotate(f"all {n} errors, number preferring correct", (3.5, 0), xycoords=("data", "axes fraction"),
               xytext=(0, -23), textcoords="offset points", ha="center", va="top", fontsize=6.3, color=NEUTRAL)
    save(fig, "fig_posttrain_explainer")


def audit(S):
    ids = sorted(S)
    n = len(ids)
    M = {m: {i: S[i][m]["margin"] for i in ids} for m, _ in CKPTS}
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT, 2.2), width_ratios=[1, 1.15])
    col = {0: NEUTRAL, 1: NEUTRAL, 2: BLUE, 3: BLUE, 4: BLUE, 5: ORANGE, 6: ORANGE, 7: ORANGE}
    for y, (m, lab) in enumerate(CKPTS):
        k = sum(v > 0 for v in M[m].values()); lo, hi = wilson(k, n); p = k / n
        a.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt="o", color=col[y], capsize=1.5, elinewidth=0.8)
        a.text(hi + 0.012, y, f"{k}/{n}", va="center", fontsize=7, color=col[y] if col[y] != NEUTRAL else DARK)
    a.set_yticks(range(len(CKPTS)), [c[1].replace("\n", " ") for c in CKPTS]); a.invert_yaxis()
    a.axvline(0.5, color=NEUTRAL, lw=0.7, ls=(0, (2, 2))); a.set_xlim(0.35, 0.9)
    a.set_xlabel("share of errors where the model prefers\nthe corrected sentence (Wilson 95% CI)")
    a.set_title("(a) Each checkpoint", loc="left")
    for y, (x0, x1, lab) in enumerate(STAGES):
        d = [M[x1][i] - M[x0][i] for i in ids]; up = sum(v > 0 for v in d)
        lo, hi = wilson(up, n); p = up / n
        wc = sum(M[x0][i] <= 0 < M[x1][i] for i in ids); cw = sum(M[x0][i] > 0 >= M[x1][i] for i in ids)
        c = BLUE if y == 0 else (ORANGE if y >= 4 else NEUTRAL)
        b.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt="s", color=c, capsize=1.5, elinewidth=0.8)
        b.text(0.83, y, f"p={sign_p(n - up, n):.2f}   +{wc} / −{cw}", va="center", fontsize=7, color=DARK)
    b.text(0.83, -0.75, "sign test   fixed / broken", fontsize=6.5, color=NEUTRAL)
    b.set_ylim(len(STAGES) - 0.5, -1.0)
    b.set_yticks(range(len(STAGES)), [s[2] for s in STAGES])
    b.axvline(0.5, color=NEUTRAL, lw=0.7, ls=(0, (2, 2))); b.set_xlim(0.3, 0.8)
    b.set_xlabel("share of errors whose margin grows\nafter the stage (Wilson 95% CI)")
    b.set_title("(b) Each training or compression stage", loc="left")
    save(fig, "fig_posttrain_audit")


if __name__ == "__main__":
    items, S = load()
    print("n =", len(S))
    explainer(items, S)
    audit(S)
