"""Appendix figures of the representation-geometry pilot, as vector PDFs at ACL text width
(replace the earlier 14-17 in wide PNGs, whose text printed at ~4-5 pt; #P046, #P047).

Reads docs/research_leads/representation_geometry_pilot/{hidden_states.npz, analysis_results.npz,
records.json}; same computations as plot.py and confound_plot.py there; numbers unchanged.
Writes paper/overleaf/figures/fig_repr_geometry_pilot.pdf and fig_confound_robustness.pdf.
    ~/.cache/morphevalheb_env/bin/python paper/figures_src/charts/make_pilot_figures.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

from paper_figstyle import (BLACK, BLUE, DARK, GREEN, NEUTRAL, ORANGE, PURPLE, REPO, SKY, TEXT,
                            VERMILLION, YELLOW, save)

PILOT = REPO / "docs/research_leads/representation_geometry_pilot"
BEST_LAYER = 24


def load():
    d = np.load(PILOT / "hidden_states.npz")
    res = np.load(PILOT / "analysis_results.npz")
    rec = json.load(open(PILOT / "records.json", encoding="utf-8"))
    return d["X_faithful"], d["X_erroneous"], res, rec


def repr_geometry():
    Xf, Xe, res, rec = load()
    n, L, _ = Xf.shape
    types = [r["error_type"] for r in rec]
    fig, ax = plt.subplots(1, 3, figsize=(TEXT, 2.15), gridspec_kw={"width_ratios": [1, 1, 1.05]})
    a = ax[0]
    a.plot(range(L), res["binary_acc"] * 100, color=DARK, marker="o", ms=2, lw=0.9)
    a.axhline(50, color=NEUTRAL, ls="--", lw=0.7)
    a.set(xlabel="layer", ylabel="probe accuracy (%)", ylim=(30, 80))
    a.set_title("(a) faithful vs. erroneous probe", loc="left")
    a = ax[1]
    a.plot(range(L), res["within_by_layer"], color=BLUE, marker="o", ms=2, label="within family")
    a.plot(range(L), res["between_by_layer"], color=VERMILLION, marker="s", ms=2, label="between families")
    a.plot(range(L), res["within2_by_layer"], color=BLUE, ls="--", lw=0.8, label="within (2 largest)")
    a.plot(range(L), res["between2_by_layer"], color=VERMILLION, ls="--", lw=0.8, label="between (2 largest)")
    a.axhline(0, color=NEUTRAL, lw=0.5)
    a.axvline(BEST_LAYER, color=BLACK, lw=0.6, ls=":")
    a.set(xlabel="layer", ylabel="mean cosine similarity")
    a.set_title(f"(b) direction similarity ($p$={float(res['perm_pvalue_all']):.3f})", loc="left")
    a.legend(fontsize=6.5, loc="upper left", handlelength=1.2)
    a = ax[2]
    diff = Xe[:, BEST_LAYER, :] - Xf[:, BEST_LAYER, :]
    pca = PCA(n_components=2)
    xy = pca.fit_transform(diff)
    ev = pca.explained_variance_ratio_
    fams = sorted(set(types), key=lambda f: -types.count(f))
    short = {"verb_gender_swap": "verb gender", "noun_gender_swap": "noun gender",
             "homographic_gender_errors": "homographic gender", "construct_state_confusion": "construct state",
             "verb_template_agency_reversal": "binyan agency", "hebrew_root_pattern_confusion": "root pattern",
             "morphological_connective_confusion": "connective"}
    for fam, c, m in zip(fams, [BLUE, ORANGE, GREEN, VERMILLION, PURPLE, SKY, YELLOW],
                         ["o", "s", "^", "D", "v", "P", "X"]):
        idx = [i for i, f in enumerate(types) if f == fam]
        a.scatter(xy[idx, 0], xy[idx, 1], color=c, marker=m, s=14, edgecolor=BLACK, lw=0.25,
                  label=f"{short.get(fam, fam)} ({len(idx)})")
    a.set(xlabel=f"PC1 ({ev[0] * 100:.0f}%)", ylabel=f"PC2 ({ev[1] * 100:.0f}%)")
    a.set_title(f"(c) error directions, layer {BEST_LAYER}", loc="left")
    a.legend(fontsize=6, loc="lower left", handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25)
    save(fig, "fig_repr_geometry_pilot")


def confound():
    Xf, Xe, _, rec = load()
    ids = np.array([r["id"] for r in rec]); types = np.array([r["error_type"] for r in rec])
    dog = {"dicta2.0_uzi", "qwen14b_juan_finder", "qwen14b_chupi_finder", "qwen14b_hason_finder"}
    is_dog = np.array([i in dog for i in ids])
    diff = Xe[:, BEST_LAYER, :] - Xf[:, BEST_LAYER, :]
    v = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-8)
    sim = v @ v.T
    vgs = np.where(types == "verb_gender_swap")[0]
    groups = {"same topic": [], "mixed topics": [], "unrelated topics": []}
    for a_ in range(len(vgs)):
        for b_ in range(a_ + 1, len(vgs)):
            i, j = vgs[a_], vgs[b_]
            k = ("same topic" if is_dog[i] and is_dog[j] else
                 "mixed topics" if is_dog[i] != is_dog[j] else "unrelated topics")
            groups[k].append(sim[i, j])
    from paper_figstyle import COL
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    rng = np.random.default_rng(0)
    for x, (k, g) in enumerate(groups.items()):
        g = np.array(g)
        ax.scatter(x + (rng.random(len(g)) - 0.5) * 0.25, g, color=NEUTRAL, s=7, zorder=2)
        se = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0
        ax.errorbar(x + 0.24, g.mean(), yerr=se, fmt="D", color=BLUE, ms=3.5, capsize=2, zorder=3)
        print(f"{k}: n={len(g)} mean={g.mean():+.3f}")
    ax.axhline(0, color=NEUTRAL, lw=0.5)
    ax.set_xticks(range(3), [f"{k}\n($n$={len(g)})" for k, g in groups.items()])
    ax.set_ylabel(f"cosine similarity, layer {BEST_LAYER}")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3, color=NEUTRAL, label="pair of error pairs"),
                       Line2D([], [], marker="D", ls="", ms=3.5, color=BLUE, label="mean ± SE")],
              loc="lower left", fontsize=7)
    save(fig, "fig_confound_robustness")


if __name__ == "__main__":
    repr_geometry()
    confound()
