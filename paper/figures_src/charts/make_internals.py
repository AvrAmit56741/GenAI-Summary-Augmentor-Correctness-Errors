"""Classifier-internals figures for the paper appendix (Exp. 20-21), in the paper style (#P042-#P047).

fig_internals_probe_patching: (a) layer-wise linear probe, faithful vs. corrupted (n=740 pairs);
(b) activation patching on one-word minimal pairs (n=80), 95% bootstrap over pairs.
fig_internals_erasure: (a) paired accuracy after erasing one direction at all 28 layers (n=148);
(b) change in share flagged when only a type-specific part is erased.

Reads saved results only (paper/results/eval/layers_probe.csv, cache/patching.jsonl,
layers_erase_summary.csv, layers_erase_summary_orth.csv). Same data as exp_paper_figs.py, redrawn.
    ~/.cache/morphevalheb_env/bin/python paper/figures_src/charts/make_internals.py
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figstyle import BLUE, DARK, EVAL, GREEN, NEUTRAL, TEXT, VERMILLION, save


def probe_patching():
    t = pd.read_csv(EVAL / "layers_probe.csv")
    pv = t.pivot_table(index="layer", columns=["model", "pool"], values="paired")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT, 2.3))
    a.plot(pv.index, pv[("ft", "cls")], color=BLUE, marker="o", ms=2.5, label="MorphEvalHeb, [CLS]")
    a.plot(pv.index, pv[("base", "cls")], color=VERMILLION, marker="s", ms=2.5, label="NeoDictaBERT base, [CLS]")
    a.plot(pv.index, pv[("ft", "hyp")], color=NEUTRAL, ls="--", lw=1.0, label="mean of summary tokens")
    a.axhline(.5, color=NEUTRAL, lw=.7, ls=(0, (2, 2)))
    a.text(27.5, .51, "chance", ha="right", va="bottom", fontsize=7, color=NEUTRAL)
    a.set(xlabel="layer", ylabel="probe paired accuracy", ylim=(.3, 1.0), xlim=(1, 28),
          xticks=[1, 4, 8, 12, 16, 20, 24, 28])
    a.grid(axis="y")
    a.set_title(f"(a) Linear probe, faithful vs. corrupted ($n{{=}}{int(t.n_units.iloc[0])}$ pairs)", loc="left")
    a.legend(loc="lower right")
    rows = [json.loads(x) for x in open(EVAL / "cache" / "patching.jsonl")]
    ok = [r for r in rows if r["status"] == "ok"]
    d = pd.DataFrame([{"u": r["unit_id"], "pos": k.split("@")[0], "layer": int(k.split("@")[1]), "v": v}
                      for r in ok for k, v in r["restore"].items()])
    rng = np.random.default_rng(0)
    for pos, lab, c, mk in [("edit", "edited word", BLUE, "o"), ("cls", "[CLS]", VERMILLION, "s"),
                            ("hyp_rest", "rest of summary", GREEN, "^"), ("article", "article", NEUTRAL, "D")]:
        g = d[d.pos == pos].pivot(index="u", columns="layer", values="v")
        m = g.mean()
        bs = np.array([g.iloc[rng.integers(0, len(g), len(g))].mean().values for _ in range(1000)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        b.plot(m.index, m.values, color=c, marker=mk, ms=2.8, label=lab)
        b.fill_between(m.index, lo, hi, color=c, alpha=.15, lw=0)
    b.axhline(0, color=NEUTRAL, lw=.7, ls=(0, (2, 2)))
    b.set(xlabel="layer", ylabel="share of faithful score restored", xlim=(1, 28),
          xticks=[1, 4, 7, 10, 13, 16, 19, 22, 25, 28])
    b.grid(axis="y")
    b.set_title(f"(b) Activation patching, one-word pairs ($n{{=}}{len(ok)}$)", loc="left")
    b.legend(loc="center left")
    save(fig, "fig_internals_probe_patching")


def erasure():
    full = pd.read_csv(EVAL / "layers_erase_summary.csv")
    orth = pd.read_csv(EVAL / "layers_erase_summary_orth.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(TEXT, 2.25), width_ratios=[1, 1.2])
    dirs = [("none", "none"), ("random", "random"), ("negation", "negation"), ("number", "number"),
            ("agreement_suffix", "agreement"), ("all_types", "shared")]
    acc = [(g.paired * g.n).sum() / g.n.sum() for g in (full[full.dir == k] for k, _ in dirs)]
    cols = [NEUTRAL, NEUTRAL, BLUE, BLUE, BLUE, VERMILLION]
    hat = ["", "//", "", "", "", ""]
    for i, (v, c, h) in enumerate(zip(acc, cols, hat)):
        a.bar(i, v, .62, color=c if not h else "white", edgecolor=c, hatch=h, lw=0.8)
        a.text(i, v + .02, f"{v:.2f}", ha="center", fontsize=7, color=DARK)
    a.axhline(.5, color=NEUTRAL, lw=.7, ls=(0, (2, 2)))
    a.set_xticks(range(len(dirs)), [l for _, l in dirs], rotation=25, ha="right")
    a.set(ylim=(0, 1.08), ylabel="paired accuracy", xlabel="direction erased at all 28 layers")
    a.grid(axis="y")
    a.set_title(f"(a) Erasing one direction ($n{{=}}{int(full[full.dir == 'none'].n.sum())}$ pairs)", loc="left")
    tests = ["negation", "number", "agreement_suffix", "other"]
    rws = ["negation", "number", "agreement_suffix", "random"]
    lab = {"agreement_suffix": "agreement"}
    pv = orth.pivot(index="dir", columns="rule", values="flagged")
    D = (pv.loc[rws, tests] - pv.loc["none", tests]).values
    im = b.imshow(D, cmap="RdBu", vmin=-.6, vmax=.6, aspect="auto")
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            b.text(j, i, f"{D[i, j]:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=7,
                   color="white" if abs(D[i, j]) > .35 else "black", fontweight="bold" if i == j else "normal")
    n = orth.groupby("rule").n.first()
    b.set_xticks(range(len(tests)), [f"{lab.get(c, c)}\n($n{{=}}{n[c]}$)" for c in tests])
    b.set_yticks(range(len(rws)), [lab.get(r, r) for r in rws])
    b.set(xlabel="error type of test sentences", ylabel="type-specific part erased")
    b.set_title("(b) Type-specific part only: change in share flagged", loc="left")
    cb = fig.colorbar(im, ax=b, shrink=.9)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    save(fig, "fig_internals_erasure")
    print("paired acc:", dict(zip([l for _, l in dirs], np.round(acc, 3))))
    print(pd.DataFrame(D, index=rws, columns=tests).round(2))


if __name__ == "__main__":
    probe_patching()
    erasure()
