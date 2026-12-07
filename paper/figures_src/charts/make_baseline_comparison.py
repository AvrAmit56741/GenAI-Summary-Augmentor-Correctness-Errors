"""Baseline comparison for the Results section: sorted dot plot of each metric's overall ROC AUC
(n=4,024) with its 95% article-grouped bootstrap CI (#P042, #P043).

Reads paper/results/eval/meta_eval.json; writes paper/overleaf/figures/fig_baseline_comparison.pdf.
    ~/.cache/morphevalheb_env/bin/python paper/figures_src/charts/make_baseline_comparison.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np

from paper_figstyle import COL, EVAL, NEUTRAL, metric_style, save


def main():
    d = json.load(open(EVAL / "meta_eval.json"))["all"]
    rows = sorted(((k, v["auc"], v["auc_ci"]) for k, v in d.items()), key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(COL, 2.75))
    for i, (name, auc, (lo, hi)) in enumerate(rows):
        st = metric_style(name)
        ax.errorbar(auc, i, xerr=[[auc - lo], [hi - auc]], fmt=st["marker"], color=st["color"],
                    ms=4.5 if name == "MorphEvalHeb" else 3.5, capsize=1.5, elinewidth=0.8)
        ax.text(min(hi, 1.0) + 0.012, i, f"{auc:.3f}", va="center", fontsize=7,
                color=st["color"] if st["color"] != NEUTRAL else "#555555",
                fontweight="bold" if name == "MorphEvalHeb" else "normal")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.axvline(0.5, color=NEUTRAL, lw=0.7, ls=(0, (2, 2)))
    ax.text(0.505, -0.9, "chance", fontsize=7, color=NEUTRAL)
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    ax.set_xlim(0.3, 1.09)
    ax.set_ylim(-1.2, len(rows) - 0.4)
    ax.set_xlabel("ROC AUC, 95% bootstrap CI ($n{=}4{,}024$)")
    save(fig, "fig_baseline_comparison")
    for name, auc, ci in rows:
        print(f"{name:24s} {auc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")


if __name__ == "__main__":
    main()
