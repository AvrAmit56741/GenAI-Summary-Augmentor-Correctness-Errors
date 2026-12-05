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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "paper/results/eval"
OUT = ROOT / "thesis/overleaf/latex/content/images"
OURS = "#C0392B"
OTHER = "#7F7F7F"
LIGHT = "#BFBFBF"

plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


scores = pd.read_csv(EVAL / "scores.csv")
y = scores["y"].to_numpy()          # 1 = faithful
p = scores["MorphEvalHeb"].to_numpy()  # P(faithful)

# ---------- calibration (Exp. 4) ----------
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

fig, ax = plt.subplots(figsize=(4.2, 3.6))
ax.plot([0, 1], [0, 1], ls="--", color=LIGHT, lw=1, label="perfect calibration")
c, a = np.array(conf), np.array(acc)
ok = ~np.isnan(c)
ax.plot(c[ok], a[ok], marker="o", color=OURS, label="MorphEvalHeb")
for ci, ai, n in zip(c[ok], a[ok], np.array(cnt)[ok]):
    ax.annotate(str(n), (ci, ai), textcoords="offset points", xytext=(4, -10), fontsize=7, color=OTHER)
ax.set_xlabel("mean predicted P(faithful) in bin")
ax.set_ylabel("observed share faithful")
ax.set_title(f"Brier {brier:.4f}, ECE {ece:.4f} (n=4,024)", fontsize=9)
ax.legend(frameon=False, fontsize=8, loc="upper left")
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
fig, ax = plt.subplots(figsize=(4.2, 3.4))
ax.plot(np.array(cov) * 100, np.array(cacc) * 100, marker="o", ms=3, color=OURS)
for d, cv, ca in zip(deltas, cov, cacc):
    if d in (0.0, 0.1, 0.2, 0.3, 0.4):
        ax.annotate(f"±{d:.1f}", (cv * 100, ca * 100), textcoords="offset points",
                    xytext=(-22, 4), fontsize=7)
ax.invert_xaxis()
ax.set_xlabel("coverage (% of pairs scored, not abstained)")
ax.set_ylabel("accuracy on covered pairs (%)")
save(fig, "ch06_selective.pdf")

# ---------- per-part AUC (meta_eval.json) ----------
meta = json.load(open(EVAL / "meta_eval.json"))
metrics = ["ROUGE-2", "BERTScore (AlephBERT)", "SummaC-ZS", "FactCG", "ENFS",
           "FineSurE", "Jev", "MorphEvalHeb"]
inj = [meta["MAFAT-Aug"][m]["auc"] for m in metrics]
nat = [meta["mFACT-He"][m]["auc"] for m in metrics]
x = np.arange(len(metrics))
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.bar(x - 0.2, inj, 0.4, color=[OURS if m == "MorphEvalHeb" else OTHER for m in metrics], label="Injected")
ax.bar(x + 0.2, nat, 0.4, color=[OURS if m == "MorphEvalHeb" else LIGHT for m in metrics],
       hatch="//", edgecolor="white", label="Natural")
ax.axhline(0.5, ls="--", lw=0.8, color="black")
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" (AlephBERT)", "\n(AlephBERT)") for m in metrics], fontsize=8)
ax.set_ylabel("ROC AUC")
ax.set_ylim(0.3, 1.02)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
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
styles = dict(zip(show, ["-", ":", "--", "-.", (0, (1, 1)), (0, (3, 1, 1, 1))]))
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for m in show:
    g = eb[eb["metric"] == m].set_index("bin").loc[order]
    ax.plot(range(4), g["detection"], marker="o", ms=4, ls=styles[m],
            color=OURS if m == "MorphEvalHeb" else OTHER, label=m)
    ax.fill_between(range(4), g["lo"], g["hi"],
                    color=OURS if m == "MorphEvalHeb" else OTHER, alpha=0.08)
ns = eb[eb["metric"] == "MorphEvalHeb"].set_index("bin").loc[order]
ax.set_xticks(range(4))
ax.set_xticklabels([f"{b}\n(n={int(n)}, {w:g} words)" for b, n, w in
                    zip(order, ns["n"], ns["median_changed_words"])], fontsize=7)
ax.axhline(0.5, ls="--", lw=0.8, color="black")
ax.set_xlabel("character similarity of corrupted summary to its reference")
ax.set_ylabel("paired detection rate")
ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
save(fig, "ch07_edit_size.pdf")

# ---------- faithful-rewrite control (Exp. 13) ----------
ctl = pd.read_csv(EVAL / "edit_size_control.csv")
keep = ["MorphEvalHeb", "SummaC-ZS", "ENFS", "FactCG", "ROUGE-2", "ROUGE-L", "Token F1", "BLEU"]
ctl = ctl.set_index("metric").loc[keep]
x = np.arange(len(keep))
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.bar(x - 0.27, ctl["detect_corr_below_gold"], 0.27, color=OTHER, label="corruption scored below reference")
ax.bar(x, ctl["false_alarm_rewrite_below_gold"], 0.27, color=LIGHT, label="faithful rewrite scored below reference")
ax.bar(x + 0.27, ctl["P_corr_below_rewrite"], 0.27,
       color=[OURS if m == "MorphEvalHeb" else "#404040" for m in keep],
       label="corruption scored below faithful rewrite")
ax.axhline(0.5, ls="--", lw=0.8, color="black")
ax.set_xticks(x)
ax.set_xticklabels(keep, fontsize=8)
ax.set_ylabel("share of pairs")
ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
save(fig, "ch07_rewrite_control.pdf")

# ---------- translate-then-check (Exp. 17) ----------
tt = pd.read_csv(EVAL / "translation_experiments_summary.csv")
tt = tt[tt["test"] == "translate-test (AUC)"]
subsets = ["All", "MAFAT-Aug", "mFACT-He"]
labels = {"All": "All (n=250)", "MAFAT-Aug": "Injected (n=125)", "mFACT-He": "Natural (n=125)"}
meas = ["FactCG on Hebrew", "FactCG after Claude Haiku 4.5 translation",
        "FactCG after Nova Micro translation", "MorphEvalHeb"]
mlab = ["FactCG, Hebrew input", "FactCG, Haiku 4.5 MT", "FactCG, Nova Micro MT", "MorphEvalHeb, Hebrew"]
cols = [LIGHT, OTHER, "#404040", OURS]
x = np.arange(len(subsets))
fig, ax = plt.subplots(figsize=(5.6, 3.2))
for i, (mm, ml, cc) in enumerate(zip(meas, mlab, cols)):
    g = tt[tt["measure"] == mm].set_index("subset").loc[subsets]
    err = [g["value"] - g["ci_low"], g["ci_high"] - g["value"]]
    ax.bar(x + (i - 1.5) * 0.2, g["value"], 0.2, yerr=err, capsize=2, color=cc, label=ml)
ax.axhline(0.5, ls="--", lw=0.8, color="black")
ax.set_xticks(x)
ax.set_xticklabels([labels[s] for s in subsets])
ax.set_ylabel("ROC AUC")
ax.set_ylim(0.4, 1.05)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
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
fig, ax = plt.subplots(figsize=(5.0, 3.2))
sv = np.array([r[1] for r in rows]); mv = np.array([r[4] for r in rows])
ax.bar(x - 0.2, sv * 100, 0.4, yerr=[(sv - [r[2] for r in rows]) * 100, ([r[3] for r in rows] - sv) * 100],
       capsize=2, color=[OURS if r[0] == "MorphEvalHeb" else OTHER for r in rows], label="one wrong word")
ax.bar(x + 0.2, mv * 100, 0.4, yerr=[(mv - [r[5] for r in rows]) * 100, ([r[6] for r in rows] - mv) * 100],
       capsize=2, color=LIGHT, label="multi-error summary (same article)")
ax.axhline(5, ls="--", lw=0.8, color="black")
ax.text(len(rows) - 0.55, 6.5, "5% false-alarm level", fontsize=7, ha="right")
ax.set_xticks(x)
ax.set_xticklabels([r[0] for r in rows])
ax.set_ylabel("% flagged at 5% false alarms (n=140)")
ax.legend(frameon=False, fontsize=8, loc="upper right")
save(fig, "ch07_single_vs_multi.pdf")
