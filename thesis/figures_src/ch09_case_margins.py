"""Ch. 9 figure: single-token fork margins (log p(correct) - log p(error)) with and
without the article, per traced case and model.

Numbers are copied by hand from docs/research_leads/causal_tracing_pilot/README.md
(cases 5, 8, 9, 10, 11; case 4 is left out because its
numbers are full-phrase scores, not a single-token fork; H1b = in context, H2 = zero context; case 9 adds the
full 9-story article from exp44). Nothing is recomputed here (#T001, #T002).
Run: ~/.cache/morphevalheb_env/bin/python thesis/figures_src/ch09_case_margins.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# (label, zero-context margin, in-context margin, model is the real erring model?)
ROWS = [
    ("Case 5  noun gender / DictaLM-3.0 (proxy)",    16.11, 17.42, False),
    ("Case 5  noun gender / Qwen3-8B (proxy)",        8.53, 12.10, False),
    ("Case 8  connective / DictaLM-3.0 (real)",      -2.23,  0.29, True),
    ("Case 8  connective / Qwen3-8B (proxy)",        -0.20,  2.19, False),
    ("Case 9  evidentiality / DictaLM-3.0 (proxy)",  -2.27,  1.33, False),
    ("Case 9  evidentiality / Qwen3-8B (proxy)",     -2.49,  2.56, False),
    ("Case 10 specificity / DictaLM-2.0 (real)",      1.595, -0.542, True),
    ("Case 10 specificity / Qwen3-8B (proxy)",        2.733,  4.41, False),
    ("Case 11 preposition / DictaLM-3.0 (proxy)",     3.22,  7.53, False),
    ("Case 11 preposition / Qwen3-8B (proxy)",        1.50, 14.69, False),
]
FULL_ARTICLE_CASE9_QWEN = -11.40  # exp44, full 9-story article

RED, GREY = "#C0392B", "#7F7F7F"
LO, HI = -15, 20

fig, ax = plt.subplots(figsize=(7.2, 4.4))
for i, (lab, z, c, real) in enumerate(ROWS):
    y = len(ROWS) - 1 - i
    zc, cc = max(min(z, HI), LO), max(min(c, HI), LO)
    ax.plot([zc, cc], [y, y], color="#BBBBBB", lw=1.5, zorder=1)
    ax.scatter([zc], [y], marker="o", facecolor="white", edgecolor=GREY, s=36, zorder=2)
    ax.scatter([cc], [y], marker="o", color=RED if real else GREY, s=40, zorder=3)
    if z < LO:
        ax.annotate(f"{z:.1f}", (LO, y), xytext=(LO + 0.4, y + 0.28), fontsize=7, color=GREY)
    if "Case 9" in lab and "Qwen" in lab:
        ax.scatter([FULL_ARTICLE_CASE9_QWEN], [y], marker="D", color="black", s=28, zorder=3)
ax.axvline(0, color="black", lw=0.8, ls=":")
ax.set_yticks(range(len(ROWS)))
ax.set_yticklabels([r[0] for r in ROWS][::-1], fontsize=7.5)
ax.set_xlim(LO, HI)
ax.set_xlabel(r"$\log p(\mathrm{correct}) - \log p(\mathrm{error})$ at the fork token"
              "\n(> 0: model prefers the correct form)", fontsize=8.5)
ax.tick_params(axis="x", labelsize=8)
from matplotlib.lines import Line2D
ax.legend(handles=[
    Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=GREY, label="no article (zero context)"),
    Line2D([], [], marker="o", ls="", color=GREY, label="with article, proxy model"),
    Line2D([], [], marker="o", ls="", color=RED, label="with article, real erring model"),
    Line2D([], [], marker="D", ls="", color="black", label="case 9, full 9-story article"),
], fontsize=7, loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
out = Path(__file__).resolve().parents[1] / "overleaf/latex/content/images/ch09_case_margins.pdf"
fig.savefig(out)
print("wrote", out)
