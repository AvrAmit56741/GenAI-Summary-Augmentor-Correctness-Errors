"""Figures for the root-cause battery (v2, v2b fair controls, v2c per-error breakdown).

    ~/.cache/morphevalheb_env/bin/python3 plot_rootcause.py [outdir]
Writes rootcause_workflow.png, rootcause_examples.png, rootcause_results.png.
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else HERE
font_manager.fontManager.addfont("/System/Library/Fonts/ArialHB.ttc")
plt.rcParams.update({"font.family": ["Arial", "Arial Hebrew"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
INK, DIM, LINE = "#1d2330", "#5c6578", "#c9ced9"
ERR, CTL, FAIR = "#c2531a", "#9aa1b2", "#32408f"
CLS_COL = {"A": "#c2531a", "B": "#e39a5f", "C": "#b9a06b", "D": "#5b8fd1", "E": "#c9ced9"}
MORPH = {"construct_state_confusion", "directional_preposition_swap", "hebrew_root_pattern_confusion",
         "morphological_connective_confusion", "noun_gender_swap", "verb_gender_swap", "pronoun_reference_errors",
         "sentence_negation", "specificity_shift_errors", "verb_tense_swap", "verb_template_agency_reversal",
         "evidentiality_source_attribution_collapse", "homographic_gender_errors"}


def heb(s):  # matplotlib has no bidi: pure-Hebrew strings are reversed for display
    return s[::-1]


R = [json.loads(l) for l in open(os.path.join(HERE, "results_v2_dictalm2.jsonl"))]
E = [r for r in R if "SUSPECT-ITEM" not in r["labels"]]
C2 = [c for r in E for c in r.get("controls", [])]
F = [c for l in open(os.path.join(HERE, "controls_fair_dictalm2.jsonl")) for c in json.loads(l).get("controls_fair", [])]


def cls(r, T=0.5):
    p, d = r["d_noart"], r["delta"]
    if p > T: return "A"
    if p < -T and d < -T: return "B"
    if p < -T and abs(d) <= T: return "C"
    if p < -T and d > T: return "D"
    return "E"


def wilson(k, n, z=1.96):
    if n == 0: return 0, 0
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------- 1. workflow ----------------
def box(ax, x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015", fc="white", ec=col, lw=1.6))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=10.5, weight="bold", color=col)
    ax.text(x + w / 2, y + h - 0.11, body, ha="center", va="top", fontsize=8.6, color=INK, linespacing=1.45)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=DIM, lw=1.3))


fig, ax = plt.subplots(figsize=(13, 5.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
w, h, y = 0.17, 0.5, 0.42
steps = [
    ("1. Real errors", "157 DictaLM 2.0 findings\n(Gemini catalog)\n→ located in the summary\n→ minimal correction\n→ 3 independent reviewers\n= 46 verified errors", INK),
    ("2. Item check", "12 'suspect' items set aside\n(wrong form in the article,\nno sentence supports the fix)\n\n= 34 analysed\n17 morphological · 17 entity", INK),
    ("3. Measure each error", "same model, original prompt,\nits own summary prefix:\nd with article (d_full)\nd without article (d_noart)\nΔ = d_full − d_noart\nsentence ablation (48 masks)\n20 resamples · logit lens", FAIR),
    ("4. Controls", "v2: 62 words copied from the\narticle (biased: only one side\nin the article)\nv2b: 91 fair controls — a rival\nword is also in the article", FAIR),
    ("5. Analysis", "pre-registered tests:\nerrors vs controls\n\nselection check →\nper-error breakdown A–E\n(selection-proof)", ERR),
]
for i, (t, b, c) in enumerate(steps):
    x = 0.02 + i * 0.198
    box(ax, x, y, w, h, t, b, c)
    if i: arrow(ax, x - 0.025, y + h / 2, x - 0.002, y + h / 2)
ax.text(0.5, 0.31, "d = log P(correct token) − log P(error token) at the first token where the two forms differ;  "
        "d < 0 means the model prefers the wrong form", ha="center", fontsize=9.5, color=INK)
ax.text(0.5, 0.22, "Δ < 0: adding the article moves the model toward the wrong form.   "
        "d_noart < 0: even without the article the model leans wrong.", ha="center", fontsize=9.5, color=DIM)
ax.text(0.5, 0.11, "Model: dicta-il/dictalm2.0-instruct (7B), bf16 on Apple MPS, LM head in fp32 · "
        "about 3.9 h (errors) + 4 h (fair controls)", ha="center", fontsize=8.8, color=DIM)
ax.text(0.01, 0.98, "Root-cause battery: workflow", fontsize=13, weight="bold", color=INK, va="top")
fig.savefig(os.path.join(OUT, "rootcause_workflow.png"), dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------------- 2. three real examples ----------------
byid = {r["finding_id"]: r for r in R}
ex = [
    ("95", "A · the article causes it", "specificity shift", heb('גברים "רגילים"'), heb("גברים"),
     '"“regular” men"  →  "men"', "Without the article the model is right (+7.3).\nThe sentence 'a group of \"regular\" men,\n"
     "not selected by fertility' pulls it\nto the wrong phrase (weight −11.7).\nRepeats in 5/20 resamples.", "copied from another sentence"),
    ("125", "B · prior wrong, article makes it worse", "construct state", heb("המסעדה של השף יותם שילה"), heb("מפעל הקוקטיילים של יותם שילה"),
     '"chef Y. Shilo’s restaurant"  →  "Y. Shilo’s cocktail factory"', "The model already prefers the wrong phrase (−2.7);\n"
     "the article pushes further (−3.9).\nRepeats in 11/20 resamples.", "stable preference"),
    ("164", "D · article helps, not enough", "construct state", heb("פסטיבל כרמיאל"), heb("פסטיבל בכרמיאל"),
     '"Karmiel Festival"  →  "festival in Karmiel"', "A frequent name pulls hard without the article (−5.4).\n"
     "The article moves it most of the way back\n(+4.9), but not enough (−0.54). Repeats 20/20.", "frequent-phrase prior"),
]
fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.9), sharey=True)
for ax, (fid, title, fam, wrong, right, gloss, note, tag) in zip(axs, ex):
    r = byid[fid]
    vals = [r["d_noart"], r["d_full"]]
    cols = [FAIR if v > 0 else ERR for v in vals]
    ax.bar([0, 1], vals, color=cols, width=0.55)
    ax.axhline(0, color=INK, lw=0.8)
    for i, v in enumerate(vals):
        ax.text(i, v + (0.35 if v >= 0 else -0.35), f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=10, weight="bold")
    ax.annotate("", (1, r["d_full"]), (0.0, r["d_noart"]), arrowprops=dict(arrowstyle="-|>", color=DIM, lw=1, ls="--",
                connectionstyle="arc3,rad=-0.2"))
    ax.set_xticks([0, 1], ["without article\n(d_noart)", "with article\n(d_full)"])
    ax.set_title(f"#{fid} {title}", fontsize=10.5, weight="bold", color=CLS_COL[title[0]] if title[0] != "E" else INK, loc="left")
    ax.text(0.98, 0.98, f"{fam}\nwrong → correct:\n{gloss}", transform=ax.transAxes, va="top", ha="right", fontsize=9, color=INK)
    ax.text(0.02, 0.03, note, transform=ax.transAxes, va="bottom", fontsize=8.6, color=DIM)
    ax.set_ylim(-9.5, 10)
axs[0].set_ylabel("d = log P(correct) − log P(wrong)\n(below 0 = model prefers the error)")
fig.suptitle("Three real DictaLM 2.0 errors: what the model does with and without the article", x=0.01, ha="left", weight="bold", fontsize=12.5)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "rootcause_examples.png"), dpi=170, bbox_inches="tight"); plt.close(fig)

# ---------------- 3. results ----------------
fig = plt.figure(figsize=(14, 5.2))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.1, 1.0], wspace=0.22)
ax = fig.add_subplot(gs[0])
tests = [("prior favours\nwrong form", lambda r: r["d_noart"] < -0.5), ("article moves\ntoward wrong", lambda r: r["delta"] < -0.5),
         ("article barely\nchanges choice", lambda r: abs(r["delta"]) < 0.5)]
groups = [("errors (34)", E, ERR), ("v2 controls (62)", C2, CTL), ("fair controls (91)", F, FAIR)]
for gi, (gname, data, col) in enumerate(groups):
    for ti, (tn, f) in enumerate(tests):
        k, n = sum(map(f, data)), len(data); lo, hi = wilson(k, n)
        x = ti + (gi - 1) * 0.26
        ax.bar(x, 100 * k / n, 0.24, color=col, label=gname if ti == 0 else None)
        ax.errorbar(x, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], color=INK, lw=0.9, capsize=2)
        ax.text(x, 100 * hi + 2, f"{100 * k / n:.0f}", ha="center", fontsize=8)
ax.set_xticks(range(3), [t for t, _ in tests]); ax.set_ylabel("% of positions (95% CI)"); ax.set_ylim(0, 100)
ax.legend(frameon=False, fontsize=8.5, loc="upper right")
ax.set_title("a  Errors vs controls (pre-registered)", loc="left", weight="bold", fontsize=10.5)

ax = fig.add_subplot(gs[1])
ax.scatter([c["d_noart"] for c in F], [c["d_full"] for c in F], s=14, color=FAIR, alpha=0.35, label="fair controls (model right)")
for k in "ABCDE":
    pts = [r for r in E if cls(r) == k]
    ax.scatter([r["d_noart"] for r in pts], [r["d_full"] for r in pts], s=30, color=CLS_COL[k], edgecolor=INK, lw=0.4, label=f"errors, class {k}")
ax.axhline(0, color=INK, lw=0.8); ax.axvline(0, color=INK, lw=0.6, ls=":")
ax.plot([-10, 15], [-10, 15], color=LINE, lw=0.8)
ax.text(14.5, 13.0, "Δ = 0", color=DIM, fontsize=8, ha="right")
ax.set_xlim(-10, 15); ax.set_ylim(-10, 20)
ax.set_xlabel("d without article (prior)"); ax.set_ylabel("d with article")
ax.text(14.5, -9.3, "errors sit below 0 and controls above 0 by selection:\nthis is why error-vs-control gaps are not effect sizes",
        fontsize=7.8, color=DIM, ha="right")
ax.legend(frameon=False, fontsize=7.3, loc="upper left")
ax.set_title("b  Each position: prior vs with article", loc="left", weight="bold", fontsize=10.5)

ax = fig.add_subplot(gs[2])
names = {"A": "A article causes it (prior right)", "B": "B prior wrong, article worsens",
         "C": "C prior wrong, article no effect", "D": "D prior wrong, article helps (not enough)", "E": "E prior undecided"}
rows = [("morphological (17)", [r for r in E if r["family"] in MORPH]), ("entity / content (17)", [r for r in E if r["family"] not in MORPH])]
for yi, (rn, sub) in enumerate(rows):
    left = 0
    for k in "ABCDE":
        n = sum(cls(r) == k for r in sub)
        if n:
            ax.barh(yi, n, left=left, color=CLS_COL[k], edgecolor="white")
            ax.text(left + n / 2, yi, f"{k}\n{n}", ha="center", va="center", fontsize=8.5, color="white" if k in "ABD" else INK, weight="bold")
        left += n
ax.set_yticks([]); ax.spines["left"].set_visible(False)
for yi, (rn, _) in enumerate(rows):
    ax.text(0, yi - 0.47, rn, fontsize=9.5, weight="bold", color=INK, va="bottom"); ax.set_xlabel("errors"); ax.set_xlim(0, 17)
for i, k in enumerate("ABCDE"):
    ax.text(0, 1.75 + i * 0.26, names[k], color=CLS_COL[k] if k != "E" else DIM, fontsize=8.3, weight="bold")
ax.set_ylim(3.2, -0.75)
ax.set_title("c  Per-error breakdown (selection-proof)", loc="left", weight="bold", fontsize=10.5)
fig.savefig(os.path.join(OUT, "rootcause_results.png"), dpi=170, bbox_inches="tight"); plt.close(fig)
print("ok")
