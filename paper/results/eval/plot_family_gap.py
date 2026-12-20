"""Figure for docs/experiments.md §25: per-family injected vs real recall, and real recall by error count.

    python plot_family_gap.py [out.png]   (default figures/family_gap.png)
"""
import ast
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures", "family_gap.png")
NAMES = {"verb_gender_swap": "verb gender", "noun_gender_swap": "noun gender",
         "subject_verb_person_mismatch": "subject–verb person*", "pronoun_reference_errors": "pronoun reference",
         "verb_tense_swap": "verb tense", "hebrew_root_pattern_confusion": "root/pattern",
         "verb_template_agency_reversal": "binyan agency reversal*", "construct_state_confusion": "construct state",
         "morphological_connective_confusion": "connective", "specificity_shift_errors": "specificity shift",
         "number_swap": "number swap", "entity_person_swap": "person swap"}
A, N = "#32408f", "#b5540f"


def wilson(k, n, z=1.96):
    q = k / n
    c = (q + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(q * (1 - q) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


t = pd.read_csv(os.path.join(HERE, "family_gap.csv"))
t = t[(t.real_n >= 8) & (t.family != "other")].copy()
t["ci"] = t.real_ci.apply(ast.literal_eval)
t = t.sort_values("real_n")

fig, ax = plt.subplots(1, 2, figsize=(10, 4.8), gridspec_kw={"width_ratios": [1.6, 1]})
for i, r in enumerate(t.itertuples()):
    if not np.isnan(r.injected_recall):
        ax[0].plot([r.real_recall, r.injected_recall], [i, i], color="#c9cdd8", lw=1.5, zorder=1)
        ax[0].plot(r.injected_recall, i, "s", color=A, ms=6, zorder=3)
    ax[0].errorbar(r.real_recall, i, xerr=[[r.real_recall - r.ci[0]], [r.ci[1] - r.real_recall]],
                   fmt="o", color=N, ms=6, capsize=2, zorder=3)
ax[0].set_yticks(range(len(t)), [f"{NAMES[f]} (n={n})" for f, n in zip(t.family, t.real_n)], fontsize=8.5)
ax[0].set_xlim(-0.02, 1.02)
ax[0].set_xlabel("share flagged (P(faithful) < 0.5)")
ax[0].plot([], [], "s", color=A, label="injected errors")
ax[0].plot([], [], "o", color=N, label="real LLM errors (95% CI)")
ax[0].legend(fontsize=8, loc="center", bbox_to_anchor=(0.74, 0.5), frameon=True, framealpha=1, edgecolor="#dbdfe8")
ax[0].set_title("(a) every family: ~97% injected vs ~10% real", fontsize=10, loc="left")

s = pd.read_csv(os.path.join(HERE, "severity.csv"))
s["flag"] = s.unfaithful_prob > 0.5
g = s.groupby(s.n_errors.clip(upper=3)).flag.agg(["sum", "size"])
p = (g["sum"] / g["size"]).values
ci = [wilson(a, b) for a, b in zip(g["sum"], g["size"])]
ax[1].bar(range(3), p, color=N, width=.55,
          yerr=[[p[i] - ci[i][0] for i in range(3)], [ci[i][1] - p[i] for i in range(3)]], capsize=3)
for i in range(3):
    ax[1].text(i, ci[i][1] + .02, f"{p[i]:.0%}\nn={g['size'].iloc[i]}", ha="center", fontsize=8)
ax[1].axhline(0.958, color=A, ls="--", lw=1.2)
ax[1].text(2.3, 0.93, "injected 96%\n(median 7 families)", fontsize=7.5, color=A, ha="right", va="top")
ax[1].set_xticks(range(3), ["1", "2", "3+"])
ax[1].set_xlabel("errors found in the real summary")
ax[1].set_ylim(0, 1)
ax[1].set_title("(b) real recall rises with error count", fontsize=10, loc="left")
for a in ax:
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
fig.text(0.01, 0.01, "* family never injected in training.  n = real summaries containing that family "
         "(265 summaries, Gemini-found errors, not human-verified).", fontsize=7.5, color="#5c6578")
plt.tight_layout(rect=(0, 0.03, 1, 1))
plt.savefig(OUT, dpi=170)
print(OUT)
