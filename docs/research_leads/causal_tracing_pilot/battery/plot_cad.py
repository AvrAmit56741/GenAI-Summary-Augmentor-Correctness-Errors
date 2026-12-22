"""CAD repair test figure: decision-point outcomes per class and alpha.
    ~/.cache/morphevalheb_env/bin/python3 plot_cad.py   -> rootcause_cad.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
# summed decision-point samples (errors, correct, other) from analysis_cad_dictalm2.txt
D = {"A": [(39, 7, 74), (75, 0, 45), (60, 0, 60)], "B": [(127, 0, 33), (78, 0, 82), (49, 0, 111)],
     "C": [(60, 0, 20), (60, 0, 20), (40, 0, 40)], "D": [(136, 28, 16), (20, 54, 106), (14, 43, 123)],
     "E": [(94, 14, 32), (81, 0, 59), (73, 0, 67)]}
N = {"A": 6, "B": 8, "C": 4, "D": 9, "E": 7}
T = {"A": "A  article causes it", "B": "B  prior wrong, article worsens", "C": "C  prior wrong, no effect",
     "D": "D  article helps, not enough", "E": "E  prior undecided"}
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(1, 5, figsize=(15, 3.9), sharey=True)
for ax, k in zip(axs, "ABCDE"):
    for i, (e, c, o) in enumerate(D[k]):
        t = e + c + o
        ax.bar(i, 100 * e / t, color="#c2531a", width=0.62)
        ax.bar(i, 100 * c / t, bottom=100 * e / t, color="#2f8f5b", width=0.62)
        ax.bar(i, 100 * o / t, bottom=100 * (e + c) / t, color="#d5d9e2", width=0.62)
    ax.set_xticks(range(3), ["α=0\n(normal)", "α=0.5", "α=1"])
    ax.set_title(f"{T[k]}  (n={N[k]})", fontsize=10, loc="left", weight="bold")
axs[0].set_ylabel("% of 20 samples per error")
h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#c2531a", "#2f8f5b", "#d5d9e2")]
fig.legend(h, ["writes the error", "writes the source's word", "writes something else"], loc="upper right", ncol=3, frameon=False)
fig.suptitle("Context-aware decoding (CAD): amplifying the article at the decision point, DictaLM 2.0", x=0.01, ha="left", weight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(HERE, "rootcause_cad.png"), dpi=170, bbox_inches="tight")
