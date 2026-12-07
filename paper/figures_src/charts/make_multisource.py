"""Multi-source claims figure (one column): (a) false alarms on faithful sentences, single- vs.
multi-source; (b) evidence finders' hit@1 for faithful vs. corrupted claims. 95% Wilson CIs.

Same data and computation as paper_figure() in paper/results/eval/exp_false_claims.py, restyled
to the paper figure rules (#P042-#P047). Writes paper/overleaf/latex/fig_multisource.pdf.
    ~/.cache/morphevalheb_env/bin/python paper/figures_src/charts/make_multisource.py
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from paper_figstyle import BLUE, COL, DARK, EVAL, LIGHT, ORANGE, REPO, save, wilson

ci = lambda s: tuple(map(float, s.strip("[]").split(",")))  # noqa: E731


def main():
    ms = pd.read_csv(EVAL / "multisource_summary.csv")
    vb = pd.read_csv(EVAL / "false_claims_verify_on_evidence.csv")
    ret = pd.read_csv(EVAL / "false_claims_retrieval.csv")
    groups = []
    for lab, m in (("SummaC\nfull art.", "SummaC-ZS"), ("Ours\nfull art.", "MorphEvalHeb")):
        r = ms[(ms.metric == m) & (ms.measure == "false_alarm_on_gold")].iloc[0]
        groups.append((lab, [(r[f"{g}_rate"], ci(r[f"{g}_ci"])) for g in ("single", "multi")]))
    q = vb[vb.premise == "top3"].set_index("group")
    groups.append(("Ours\ntop-3", [(q.at[g, "false_alarm"], ci(q.at[g, "fa_ci"])) for g in ("single", "multi")]))

    fig, ax = plt.subplots(1, 2, figsize=(COL, 2.05), gridspec_kw={"width_ratios": [3, 2]})
    w = 0.38
    styles = [dict(color=BLUE, label="single-source"),
              dict(color="white", edgecolor=BLUE, hatch="////", label="multi-source")]
    x = np.arange(len(groups))
    for j, st in enumerate(styles):
        v = np.array([g[1][j][0] for g in groups])
        lo = np.array([g[1][j][1][0] for g in groups]); hi = np.array([g[1][j][1][1] for g in groups])
        ax[0].bar(x + (j - .5) * w, v * 100, w, yerr=[(v - lo) * 100, (hi - v) * 100], capsize=1.5,
                  lw=0.6, error_kw={"lw": .6}, **st)
    ax[0].set_xticks(x, [g[0] for g in groups])
    ax[0].set_ylabel("% faithful flagged")
    ax[0].set_ylim(0, 128); ax[0].set_yticks([0, 25, 50, 75, 100])
    ax[0].set_title("(a) verification", loc="left")
    ax[0].legend(loc="upper center", fontsize=7, ncol=2, handlelength=1.1, columnspacing=0.6)

    fins = [("NLI", "nli"), ("rerank\n+lexical", "rerank+lex")]
    styles2 = [dict(color=DARK, label="faithful"),
               dict(color="white", edgecolor=ORANGE, hatch="xxxx", label="corrupted")]
    x = np.arange(len(fins))
    for j, (c, st) in enumerate(zip(("correct", "false"), styles2)):
        vals = [ret[(ret.finder == f) & (ret.claim == c)].hit1 for _, f in fins]
        v = np.array([s.mean() for s in vals])
        lo = np.array([wilson(int(s.sum()), len(s))[0] for s in vals])
        hi = np.array([wilson(int(s.sum()), len(s))[1] for s in vals])
        ax[1].bar(x + (j - .5) * w, v * 100, w, yerr=[(v - lo) * 100, (hi - v) * 100], capsize=1.5,
                  lw=0.6, error_kw={"lw": .6}, **st)
        print("hit@1", c, dict(zip([f for f, _ in fins], v.round(3))))
    ax[1].set_xticks(x, [f[0] for f in fins])
    ax[1].set_ylabel("% source at rank 1")
    ax[1].set_ylim(0, 128); ax[1].set_yticks([0, 25, 50, 75, 100])
    ax[1].set_title("(b) evidence", loc="left")
    ax[1].legend(loc="upper center", fontsize=7, ncol=2, handlelength=1.1, columnspacing=0.5)
    save(fig, "fig_multisource", folder=REPO / "paper/overleaf/latex")


if __name__ == "__main__":
    main()
