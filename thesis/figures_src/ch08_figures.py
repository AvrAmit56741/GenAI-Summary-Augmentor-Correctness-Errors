"""Vector redraws of three Chapter 8 figures, from saved results only (no model runs).

ch08_morph_attack.pdf    <- paper/results/eval/morph_attack_summary.csv           (Exp. 21)
ch08_repr_geometry.pdf   <- docs/research_leads/representation_geometry_pilot/
                            hidden_states.npz, analysis_results.npz, records.json
ch08_confound.pdf        <- same pilot files; same computation as confound_plot.py

They replace the earlier PNG versions (morph_attack.png, fig_repr_geometry_pilot.png,
fig_confound_robustness.png); the numbers are unchanged.
Run: ~/.cache/morphevalheb_env/bin/python thesis/figures_src/ch08_figures.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

from thesis_figstyle import (BLACK, BLUE, DARK, FULL, GREEN, NEUTRAL, ORANGE, PURPLE, ROOT, SKY,
                             VERMILLION, YELLOW, save, size)

PILOT = ROOT / "docs/research_leads/representation_geometry_pilot"
BEST_LAYER = 24


def morph_attack():
    t = pd.read_csv(ROOT / "paper/results/eval/morph_attack_summary.csv").sort_values("missed_rate")
    fig, ax = plt.subplots(figsize=size(0.75 * FULL, 0.5))
    yy = np.arange(len(t))
    ctrl = t.kind == "negation"
    for mask, color, marker in ((~ctrl, BLUE, "o"), (ctrl, NEUTRAL, "s")):
        g = t[mask]
        ax.errorbar(g.missed_rate * 100, yy[mask.to_numpy()],
                    xerr=[(g.missed_rate - g.ci_lo) * 100, (g.ci_hi - g.missed_rate) * 100],
                    fmt=marker, color=color, ms=5, capsize=2, lw=0.9)
    ax.set_yticks(yy, [f"{k.replace('_', ' ')}{' (control)' if k == 'negation' else ''} (n={n})"
                       for k, n in zip(t.kind, t.n_edits)])
    ax.set_xlim(0, 102)
    ax.set_xlabel("% of edits missed (p(faithful) ≥ 0.5), 95% CI")
    save(fig, "ch08_morph_attack.pdf")


def load_pilot():
    data = np.load(PILOT / "hidden_states.npz")
    res = np.load(PILOT / "analysis_results.npz")
    records = json.load(open(PILOT / "records.json", encoding="utf-8"))
    return data["X_faithful"], data["X_erroneous"], res, records


def repr_geometry():
    Xf, Xe, res, records = load_pilot()
    n, L, _ = Xf.shape
    types = [r["error_type"] for r in records]
    fig, axd = plt.subplot_mosaic("ab;cL", figsize=size(FULL, 0.86),
                                  gridspec_kw={"width_ratios": [1, 1]})
    # (a) binary probe per layer
    ax = axd["a"]
    ax.plot(range(L), res["binary_acc"] * 100, color=DARK, marker="o", ms=2.5, lw=1.1)
    ax.axhline(50, color=NEUTRAL, ls="--", lw=0.8)
    ax.set(xlabel="layer", ylabel="probe accuracy (%)", ylim=(30, 80))
    ax.set_title("(a) faithful vs. erroneous probe", loc="left")
    # (b) within vs between family similarity
    ax = axd["b"]
    ax.plot(range(L), res["within_by_layer"], color=BLUE, marker="o", ms=2.5, label="within family (7)")
    ax.plot(range(L), res["between_by_layer"], color=VERMILLION, marker="s", ms=2.5, label="between families (7)")
    ax.plot(range(L), res["within2_by_layer"], color=BLUE, ls="--", lw=0.9, label="within (2 largest)")
    ax.plot(range(L), res["between2_by_layer"], color=VERMILLION, ls="--", lw=0.9, label="between (2 largest)")
    ax.axhline(0, color=NEUTRAL, lw=0.6)
    ax.axvline(BEST_LAYER, color=BLACK, lw=0.7, ls=":")
    ax.set(xlabel="layer", ylabel="mean cosine similarity")
    ax.set_title("(b) error-direction similarity", loc="left")
    ax.legend(fontsize=8, loc="upper left")
    # (c) PCA of direction vectors at layer 24
    ax = axd["c"]
    diff = Xe[:, BEST_LAYER, :] - Xf[:, BEST_LAYER, :]
    pca = PCA(n_components=2)
    xy = pca.fit_transform(diff)
    ev = pca.explained_variance_ratio_
    fams = sorted(set(types), key=lambda f: -types.count(f))
    colors = [BLUE, ORANGE, GREEN, VERMILLION, PURPLE, SKY, YELLOW]
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    handles = []
    for fam, c, m in zip(fams, colors, markers):
        idx = [i for i, f in enumerate(types) if f == fam]
        ax.scatter(xy[idx, 0], xy[idx, 1], color=c, marker=m, s=28, edgecolor=BLACK, lw=0.3)
        handles.append(Line2D([], [], color=c, marker=m, ls="", mec=BLACK, mew=0.3,
                              label=f"{fam.replace('_', ' ')} ({len(idx)})"))
    ax.set(xlabel=f"PC1 ({ev[0] * 100:.0f}% of variance)", ylabel=f"PC2 ({ev[1] * 100:.0f}%)")
    ax.set_title(f"(c) error directions, layer {BEST_LAYER}", loc="left")
    axd["L"].axis("off")
    axd["L"].legend(handles=handles, loc="center left", fontsize=8.5, title="error family (n)",
                    title_fontsize=9)
    print(f"geometry: n={n}, PCA variance {ev[:2].round(3)}, "
          f"perm p all={float(res['perm_pvalue_all']):.4f} big2={float(res['perm_pvalue_big2']):.4f}")
    save(fig, "ch08_repr_geometry.pdf")


def confound():
    Xf, Xe, _, records = load_pilot()
    ids = np.array([r["id"] for r in records])
    types = np.array([r["error_type"] for r in records])
    dog_ids = {"dicta2.0_uzi", "qwen14b_juan_finder", "qwen14b_chupi_finder", "qwen14b_hason_finder"}
    is_dog = np.array([i in dog_ids for i in ids])
    diff = Xe[:, BEST_LAYER, :] - Xf[:, BEST_LAYER, :]
    v = diff / (np.linalg.norm(diff, axis=1, keepdims=True) + 1e-8)
    sim = v @ v.T
    vgs = np.where(types == "verb_gender_swap")[0]
    groups = {"same topic": [], "mixed topics": [], "unrelated topics": []}
    for a in range(len(vgs)):
        for b in range(a + 1, len(vgs)):
            i, j = vgs[a], vgs[b]
            key = ("same topic" if is_dog[i] and is_dog[j]
                   else "mixed topics" if is_dog[i] != is_dog[j] else "unrelated topics")
            groups[key].append(sim[i, j])
    fig, ax = plt.subplots(figsize=size(0.6 * FULL, 0.8))
    rng = np.random.default_rng(0)
    for x, (k, g) in enumerate(groups.items()):
        g = np.array(g)
        ax.scatter(x + (rng.random(len(g)) - 0.5) * 0.25, g, color=NEUTRAL, s=14, zorder=2)
        se = g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else 0
        ax.errorbar(x + 0.25, g.mean(), yerr=se, fmt="D", color=BLUE, ms=5, capsize=3, zorder=3)
        print(f"confound {k}: n={len(g)} mean={g.mean():+.3f}")
    ax.axhline(0, color=NEUTRAL, lw=0.6)
    ax.set_xticks(range(3), [f"{k}\n(n={len(g)})" for k, g in groups.items()])
    ax.set_ylabel(f"cosine similarity of error\ndirections, layer {BEST_LAYER}")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=NEUTRAL, label="pair of error pairs"),
                       Line2D([], [], marker="D", ls="", color=BLUE, label="mean ± SE")],
              loc="lower left", fontsize=8.5)
    save(fig, "ch08_confound.pdf")


if __name__ == "__main__":
    morph_attack()
    repr_geometry()
    confound()
