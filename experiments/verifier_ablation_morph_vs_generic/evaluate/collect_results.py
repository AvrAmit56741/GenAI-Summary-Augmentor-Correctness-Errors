"""Build the ablation result tables from the row scores in ../results/scores.

Inputs : ../results/scores/sparse_eval_ablation_<run>_seed<seed>.jsonl  (one line per row of the evaluation file: row, p)
         eval_sparse_heldout.csv (override with EVAL_CSV)
Outputs: ../results/ablation_results.csv   one line per run and seed
         ../results/ablation_summary.md    mean and range over seeds, and the planned comparisons with intervals

Measures, all on summaries with ONE corrupted claim unless stated, at the threshold that gives 5% false alarms on the
faithful summaries of the same file (set per model):
  hebrew_specific  flagged rate on the Hebrew-specific families          <- primary
  generic          flagged rate on the generic families without negation
  negation         flagged rate on sentence negation
  k2, k3           two and three corrupted claims
  auc_single       AUC, faithful vs. one corrupted claim (threshold-free)
Comparisons: difference of flagged rates between two runs (flags averaged over seeds, then over examples), with a
95% interval from 2,000 bootstrap resamples of articles.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CSV = os.environ.get("EVAL_CSV", os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets",
                                              "4_verifier_retrain_sparse_errors", "eval_sparse_heldout.csv"))
MORPH = {"construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors", "specificity_shift_errors",
         "verb_tense_swap", "verb_gender_swap", "noun_gender_swap", "idiom_collocation_corruption",
         "morphological_connective_confusion", "directional_preposition_swap", "homographic_gender_errors"}
COMPARISONS = [("A2", "A1", "hebrew_specific"), ("A2", "A1", "generic"), ("A3", "A1", "hebrew_specific"), ("A3", "A2", "generic"),
               ("A3", "A1", "single_all"), ("A2b", "A1b", "hebrew_specific_no_construct")]

d = pd.read_csv(CSV).reset_index(names="row")
single = d.neg_type == "single"
G = {"hebrew_specific": single & d.error_types.isin(MORPH),
     "hebrew_specific_no_construct": single & d.error_types.isin(MORPH - {"construct_state_confusion"}),
     "generic": single & ~d.error_types.isin(MORPH | {"sentence_negation"}),
     "negation": single & (d.error_types == "sentence_negation"),
     "single_all": single, "k2": d.neg_type == "k2", "k3": d.neg_type == "k3"}
faithful = d.label == "entailment"

rows, flags = [], {}
for f in sorted(glob.glob(os.path.join(RES, "scores", "sparse_eval_ablation_*.jsonl"))):
    m = re.search(r"ablation_(.+)_seed(\d+)\.jsonl$", f)
    run, seed = m.group(1), int(m.group(2))
    p = d.row.map({r["row"]: r["p"] for r in map(json.loads, open(f))})
    if p.isna().any():
        print(f"skipping {os.path.basename(f)}: {int(p.isna().sum())} rows not scored"); continue
    thr = float(np.quantile(p[faithful], 0.05))
    flag = (p < thr).astype(float)
    flags.setdefault(run, []).append(flag.values)
    r = dict(run=run, seed=seed, threshold=thr, n_faithful=int(faithful.sum()))
    for k, sel in G.items():
        r[k] = float(flag[sel].mean()); r[f"n_{k}"] = int(sel.sum())
    r["auc_single"] = float(roc_auc_score(np.r_[np.ones(faithful.sum()), np.zeros(single.sum())], np.r_[p[faithful], p[single]]))
    r["flagged_at_0.5_single"] = float((p[single] < 0.5).mean())
    rows.append(r)
if not rows:
    raise SystemExit("no score files in results/scores yet")
t = pd.DataFrame(rows).sort_values(["run", "seed"]); t.to_csv(os.path.join(RES, "ablation_results.csv"), index=False)

keys = list(G) + ["auc_single"]
out = ["# Ablation results", "", f"Evaluation file: `{os.path.basename(CSV)}` ({int(faithful.sum())} faithful summaries; "
       + ", ".join(f"{k} n={int(s.sum())}" for k, s in G.items()) + ").", "",
       "## Mean over seeds (lowest to highest seed in brackets)", "", "| run | seeds | " + " | ".join(keys) + " |", "|---|---|" + "---|" * len(keys)]
for run, g in t.groupby("run"):
    out.append(f"| {run} | {len(g)} | " + " | ".join(f"{g[k].mean():.3f} [{g[k].min():.3f}, {g[k].max():.3f}]" for k in keys) + " |")
out += ["", "## Planned comparisons (difference of flagged rates, 95% interval over articles)", "",
        "| comparison | measure | difference | 95% interval | seeds |", "|---|---|---|---|---|"]
rng = np.random.default_rng(13); docs = d.doc_id.astype(str).values; uniq = np.unique(docs)
idx = {u: np.where(docs == u)[0] for u in uniq}
for a, b, k in COMPARISONS:
    if a not in flags or b not in flags: continue
    diff = np.mean(flags[a], 0) - np.mean(flags[b], 0); sel = G[k].values
    boot = []
    for _ in range(2000):
        ii = np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]); ii = ii[sel[ii]]
        if len(ii): boot.append(diff[ii].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out.append(f"| {a} minus {b} | {k} | {diff[sel].mean():+.3f} | [{lo:+.3f}, {hi:+.3f}] | {len(flags[a])} vs {len(flags[b])} |")
open(os.path.join(RES, "ablation_summary.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
