"""Figures and derived numbers for thesis Chapters 6-7 and Appendices C/F.

Reads only saved result files (no model inference):
  paper/results/eval/scores.csv                  per-pair scores of every metric (n=4,024)
  paper/results/eval/meta_eval.json              AUC / BAcc / tau_b per metric and part
  paper/results/eval/edit_size_bins.csv          detection by edit size (Exp. 13)
  paper/results/eval/edit_size_control.csv       faithful-rewrite control (Exp. 13)
  paper/results/eval/translation_experiments_summary.csv   translate-then-check (Exp. 17)
  paper/results/eval/single_edit_baselines_summary.csv     one-wrong-word test (Exp. 21)
  docs/research_leads/jev_judge_pilot/jev_single_edit_summary.csv

Writes PDFs to thesis/overleaf/latex/content/images/ and prints the derived
numbers quoted in the text (calibration, selective prediction, per-source AUC).

Run from the repository root:
  ~/.cache/morphevalheb_env/bin/python thesis/figures_src/ch06_ch07_figures.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from thesis_figstyle import (BLUE, DARK, FULL, GREEN, HALF, LIGHT, NEUTRAL, ROOT,
                             metric_style, save, size)

EVAL = ROOT / "paper/results/eval"
OURS = BLUE

scores = pd.read_csv(EVAL / "scores.csv")
y = scores["y"].to_numpy()          # 1 = faithful
p = scores["MorphEvalHeb"].to_numpy()  # P(faithful)

# ---------- calibration (Exp. 4): reliability diagram + bin counts ----------
brier = float(np.mean((p - y) ** 2))
bins = np.linspace(0, 1, 11)
idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
ece, conf, acc, cnt = 0.0, [], [], []
for b in range(10):
    m = idx == b
    if m.sum() == 0:
        conf.append(np.nan); acc.append(np.nan); cnt.append(0); continue
    conf.append(p[m].mean()); acc.append(y[m].mean()); cnt.append(int(m.sum()))
    ece += m.mean() * abs(p[m].mean() - y[m].mean())
print(f"Brier={brier:.4f} ECE={ece:.4f} saturated={np.mean((p < 0.01) | (p > 0.99)):.3f}")
print("bin counts", cnt)

fig, (ax, axh) = plt.subplots(2, 1, figsize=size(HALF, 1.25), sharex=True,
                              gridspec_kw={"height_ratios": [3, 1]})
ax.plot([0, 1], [0, 1], ls="--", color=NEUTRAL, lw=0.8, label="perfect calibration")
c, a = np.array(conf), np.array(acc)
ok = ~np.isnan(c)
ax.plot(c[ok], a[ok], label="MorphEvalHeb", **metric_style("MorphEvalHeb"))
ax.set_ylabel("observed share faithful")
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.legend(loc="upper left")
axh.bar((bins[:-1] + bins[1:]) / 2, cnt, width=0.09, color=LIGHT, edgecolor=DARK, lw=0.5)
axh.set_yscale("log")
axh.set_ylabel("pairs")
axh.set_xlabel("predicted P(faithful), 10 equal-width bins")
save(fig, "ch06_calibration.pdf")

# ---------- selective prediction (Exp. 7) ----------
pred = (p >= 0.5).astype(int)
correct = pred == y
deltas = np.round(np.arange(0, 0.451, 0.025), 3)
cov, cacc, rows = [], [], []
for d in deltas:
    abst = (p > 0.5 - d) & (p < 0.5 + d) if d > 0 else np.zeros_like(p, bool)
    kept = ~abst
    cov.append(kept.mean()); cacc.append(correct[kept].mean())
    rows.append((d, kept.mean(), correct[kept].mean(), int(abst.sum()),
                 correct[abst].mean() if abst.sum() else np.nan))
for r in rows:
    if r[0] in (0.0, 0.1, 0.2, 0.3):
        print("band +-%.2f coverage %.4f covered_acc %.4f abstained %d abstained_acc %s" % r)
fig, ax = plt.subplots(figsize=size(HALF, 1.25))
ax.plot(np.array(cov) * 100, np.array(cacc) * 100, ms=3, **metric_style("MorphEvalHeb"))
for d, cv, ca in zip(deltas, cov, cacc):
    if d in (0.0, 0.1, 0.2, 0.3, 0.4):
        ax.annotate(f"±{d:.1f}", (cv * 100, ca * 100), textcoords="offset points",
                    xytext=(-20, 5), fontsize=9)
ax.invert_xaxis()
ax.set_xlabel("coverage (% of pairs not abstained)")
ax.set_ylabel("accuracy on covered pairs (%)")
save(fig, "ch06_selective.pdf")

# ---------- per-part AUC (meta_eval.json): dot plot with 95% bootstrap CIs ----------
meta = json.load(open(EVAL / "meta_eval.json"))
metrics = ["ROUGE-2", "BERTScore (AlephBERT)", "SummaC-ZS", "FactCG", "ENFS",
           "FineSurE", "Jev", "MorphEvalHeb"]
inj = [meta["MAFAT-Aug"][m]["auc"] for m in metrics]
nat = [meta["mFACT-He"][m]["auc"] for m in metrics]
fig, ax = plt.subplots(figsize=size(FULL, 0.5))
yy = np.arange(len(metrics))
for part, off, filled in (("MAFAT-Aug", 0.15, True), ("mFACT-He", -0.15, False)):
    for i, m in enumerate(metrics):
        r = meta[part][m]; st = metric_style(m)
        lo, hi = r.get("auc_ci", [r["auc"], r["auc"]])
        ax.errorbar(r["auc"], i + off, xerr=[[r["auc"] - lo], [hi - r["auc"]]], fmt=st["marker"],
                    color=st["color"], mfc=st["color"] if filled else "white", ms=5, capsize=2, lw=0.9)
ax.axvline(0.5, ls="--", lw=0.8, color=NEUTRAL)
ax.text(0.505, len(metrics) - 0.45, "chance", fontsize=9, color=NEUTRAL)
ax.set_yticks(yy, metrics)
ax.set_xlabel("ROC AUC (95% article-grouped bootstrap CI)")
ax.set_xlim(0.3, 1.0)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=DARK, label="Injected (filled)"),
                   Line2D([], [], marker="o", ls="", color=DARK, mfc="white", label="Natural (open)")],
          loc="lower right")
save(fig, "ch06_part_auc.pdf")
for m, a, b in zip(metrics, inj, nat):
    print(f"{m}: Injected {a:.3f} Natural {b:.3f}")

# ---------- per-source AUC on Injected (derived) ----------
inj_df = scores[scores["part"] == "MAFAT-Aug"]
for src, g in inj_df.groupby("source"):
    if g["y"].nunique() < 2:
        continue
    print(f"source {src}: n={len(g)} faithful={int(g['y'].sum())} "
          f"AUC ours={roc_auc_score(g['y'], g['MorphEvalHeb']):.3f} "
          f"Jev={roc_auc_score(g['y'], g['Jev']):.3f}")

# ---------- detection vs edit size (Exp. 13) ----------
eb = pd.read_csv(EVAL / "edit_size_bins.csv")
order = ["0.80-0.90", "0.90-0.95", "0.95-0.98", ">=0.98"]
show = ["MorphEvalHeb", "ROUGE-2", "SummaC-ZS", "FactCG", "ENFS", "BERTScore (heBERT)"]
fig, ax = plt.subplots(figsize=size(FULL, 0.55))
for m in show:
    g = eb[eb["metric"] == m].set_index("bin").loc[order]
    st = metric_style(m)
    ax.plot(range(4), g["detection"], ls="-" if m == "MorphEvalHeb" else "--",
            lw=1.6 if m == "MorphEvalHeb" else 1.0, label=m, **st)
    ax.fill_between(range(4), g["lo"], g["hi"], color=st["color"], alpha=0.10, lw=0)
ns = eb[eb["metric"] == "MorphEvalHeb"].set_index("bin").loc[order]
ax.set_xticks(range(4))
ax.set_xticklabels([f"{b}\n(n={int(n)}, {w:g} words)" for b, n, w in
                    zip(order, ns["n"], ns["median_changed_words"])])
ax.axhline(0.5, ls=":", lw=0.8, color=NEUTRAL)
ax.set_xlabel("character similarity of corrupted summary to its reference")
ax.set_ylabel("paired detection rate")
ax.set_ylim(0, 1.05)
ax.legend(ncol=3, loc="lower left")
save(fig, "ch07_edit_size.pdf")

# ---------- faithful-rewrite control (Exp. 13) ----------
ctl = pd.read_csv(EVAL / "edit_size_control.csv")
keep = ["MorphEvalHeb", "SummaC-ZS", "ENFS", "FactCG", "ROUGE-2", "ROUGE-L", "Token F1", "BLEU"]
ctl = ctl.set_index("metric").loc[keep]
x = np.arange(len(keep))
fig, ax = plt.subplots(figsize=size(FULL, 0.52))
ax.bar(x - 0.27, ctl["detect_corr_below_gold"], 0.27, color=DARK, label="corruption scored below reference")
ax.bar(x, ctl["false_alarm_rewrite_below_gold"], 0.27, color="white", edgecolor=DARK, hatch="////",
       lw=0.5, label="faithful rewrite scored below reference")
ax.bar(x + 0.27, ctl["P_corr_below_rewrite"], 0.27, color=BLUE,
       label="corruption scored below faithful rewrite")
ax.axhline(0.5, ls=":", lw=0.8, color=NEUTRAL)
ax.set_xticks(x, keep, rotation=20, ha="right", rotation_mode="anchor")
ax.set_ylabel("share of pairs")
ax.set_ylim(0, 1.05)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, "ch07_rewrite_control.pdf")

# ---------- translate-then-check (Exp. 17): dot plot with 95% CIs ----------
tt = pd.read_csv(EVAL / "translation_experiments_summary.csv")
tt = tt[tt["test"] == "translate-test (AUC)"]
subsets = ["All", "MAFAT-Aug", "mFACT-He"]
labels = {"All": "All (n=250)", "MAFAT-Aug": "Injected (n=125)", "mFACT-He": "Natural (n=125)"}
meas = [("FactCG on Hebrew", "FactCG, Hebrew input", GREEN, "s", "white"),
        ("FactCG after Claude Haiku 4.5 translation", "FactCG, Haiku 4.5 MT", GREEN, "s", GREEN),
        ("FactCG after Nova Micro translation", "FactCG, Nova Micro MT", GREEN, "^", GREEN),
        ("MorphEvalHeb", "MorphEvalHeb, Hebrew", BLUE, "o", BLUE)]
fig, ax = plt.subplots(figsize=size(FULL, 0.48))
for i, (mm, ml, cc, mk, fc) in enumerate(meas):
    g = tt[tt["measure"] == mm].set_index("subset").loc[subsets]
    yy = np.arange(len(subsets))[::-1] + (1.5 - i) * 0.17
    ax.errorbar(g["value"], yy, xerr=[g["value"] - g["ci_low"], g["ci_high"] - g["value"]],
                fmt=mk, color=cc, mfc=fc, ms=5, capsize=2, lw=0.9, label=ml)
ax.axvline(0.5, ls="--", lw=0.8, color=NEUTRAL)
ax.set_yticks(np.arange(len(subsets))[::-1], [labels[s] for s in subsets])
ax.set_xlabel("ROC AUC (95% bootstrap CI)")
ax.set_xlim(0.4, 1.02)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
save(fig, "ch07_translate_test.pdf")

# ---------- one wrong word vs multi-error (Exp. 21 + Jev) ----------
se = pd.read_csv(EVAL / "single_edit_baselines_summary.csv")
jev = pd.read_csv(ROOT / "docs/research_leads/jev_judge_pilot/jev_single_edit_summary.csv")
rows = []
for m in ["MorphEvalHeb", "SummaC-ZS", "FactCG"]:
    s = se[(se.metric == m) & (se.version == "single")].iloc[0]
    mu = se[(se.metric == m) & (se.version == "multi")].iloc[0]
    rows.append((m, s.flagged, s.ci_lo, s.ci_hi, mu.flagged, mu.ci_lo, mu.ci_hi))
s = jev[jev.version == "single"].iloc[0]; mu = jev[jev.version == "multi"].iloc[0]
rows.append(("Jev", s.flagged, s.ci_lo, s.ci_hi, mu.flagged, mu.ci_lo, mu.ci_hi))
rows.sort(key=lambda r: r[0] != "MorphEvalHeb")
x = np.arange(len(rows))
fig, ax = plt.subplots(figsize=size(0.75 * FULL, 0.62))
sv = np.array([r[1] for r in rows]); mv = np.array([r[4] for r in rows])
cols = [metric_style(r[0])["color"] for r in rows]
ax.bar(x - 0.2, sv * 100, 0.4, yerr=[(sv - [r[2] for r in rows]) * 100, ([r[3] for r in rows] - sv) * 100],
       capsize=2, color=cols, error_kw={"lw": 0.8})
ax.bar(x + 0.2, mv * 100, 0.4, yerr=[(mv - [r[5] for r in rows]) * 100, ([r[6] for r in rows] - mv) * 100],
       capsize=2, color="white", edgecolor=cols, hatch="////", lw=0.8, error_kw={"lw": 0.8})
ax.axhline(5, ls="--", lw=0.8, color=NEUTRAL)
ax.set_xticks(x, [r[0] for r in rows])
ax.set_ylabel("% flagged at 5% false alarms")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=DARK, label="one wrong word (n=140)"),
                   Patch(facecolor="white", edgecolor=DARK, hatch="////", label="multi-error summary"),
                   Line2D([], [], ls="--", lw=0.8, color=NEUTRAL, label="5% false-alarm level")],
          loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
save(fig, "ch07_single_vs_multi.pdf")
