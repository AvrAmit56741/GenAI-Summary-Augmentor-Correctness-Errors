"""Baseline comparison for the Results section: each metric's ROC AUC on the two benchmark parts
(Injected, n=1,889; Natural, n=2,135) with its 95% article-grouped bootstrap CI (#P042, #P043).
Per-part panels replaced the pooled plot on 2026-12-22: the parts are the primary results.

Reads paper/results/eval/meta_eval.json and geval_meta_eval.json; writes paper/overleaf/figures/fig_baseline_comparison.pdf.
    ~/.cache/morphevalheb_env/bin/python paper/figures_src/charts/make_baseline_comparison.py
"""
import json

import matplotlib.pyplot as plt

from paper_figstyle import COL, EVAL, NEUTRAL, metric_style, save

PARTS = [("MAFAT-Aug", "Injected ($n{=}1{,}889$)"), ("mFACT-He", "Natural ($n{=}2{,}135$)")]


def main():
    d = json.load(open(EVAL / "meta_eval.json"))
    g = json.load(open(EVAL / "geval_meta_eval.json"))          # G-Eval was scored separately (exp_geval.py)
    for part in d:
        d[part]["G-Eval"] = g[part]["G-Eval (GPT-4o-mini)"]
    names = sorted(d["MAFAT-Aug"], key=lambda k: (k == "MorphEvalHeb", d["MAFAT-Aug"][k]["auc"] + d["mFACT-He"][k]["auc"]))
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.9), sharey=True)
    for ax, (part, title) in zip(axes, PARTS):
        for i, name in enumerate(names):
            auc, (lo, hi) = d[part][name]["auc"], d[part][name]["auc_ci"]
            st = metric_style(name)
            ax.errorbar(auc, i, xerr=[[auc - lo], [hi - auc]], fmt=st["marker"], color=st["color"],
                        ms=4.5 if name == "MorphEvalHeb" else 3.2, capsize=1.3, elinewidth=0.7)
            ax.text(1.07, i, f"{auc:.3f}", va="center", fontsize=5.6,
                    color=st["color"] if st["color"] != NEUTRAL else "#555555",
                    fontweight="bold" if name == "MorphEvalHeb" else "normal")
        ax.axvline(0.5, color=NEUTRAL, lw=0.7, ls=(0, (2, 2)))
        ax.grid(axis="x")
        ax.set_axisbelow(True)
        ax.set_xlim(0.25, 1.29)
        ax.set_xticks([0.4, 0.6, 0.8, 1.0])
        ax.set_ylim(-0.7, len(names) - 0.4)
        ax.set_title(title, fontsize=7.5)
        ax.set_xlabel("ROC AUC", fontsize=7)
        ax.tick_params(labelsize=6.5)
    axes[0].set_yticks(range(len(names)), names)
    axes[0].get_yticklabels()[-1].set_fontweight("bold")
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_baseline_comparison")
    for name in names:
        print(f"{name:26s} Inj {d['MAFAT-Aug'][name]['auc']:.3f}  Nat {d['mFACT-He'][name]['auc']:.3f}")


if __name__ == "__main__":
    main()
