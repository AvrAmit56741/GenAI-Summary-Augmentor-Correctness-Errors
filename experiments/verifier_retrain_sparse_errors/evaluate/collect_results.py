"""Build the held-out sparse-error tables from the row scores in ../results/scores (same method as the ablation folder).
The released verifier appears as run "released" (seed 0); R0 is the control (released data, new seed).

Inputs : ../results/scores/sparse_eval_<PREFIX>_<run>_seed<seed>.jsonl  (one line per row of the evaluation file: row, p)
         eval_sparse_heldout.csv (override with EVAL_CSV)
Outputs: ../results/<PREFIX>_results.csv   one line per run and seed
         ../results/<PREFIX>_summary.md    mean and range over seeds, and the planned comparisons with intervals

Groups (summaries with ONE corrupted claim unless stated): hebrew_specific, hebrew_specific_no_construct, generic
(without negation), negation, single_all, k2, k3 (two and three corrupted claims).
Two measures per group, each against the faithful summaries of the same file:
  auc_<group>   AUC, threshold-free
  <group>       flagged rate at the threshold that gives 5% false alarms on the faithful summaries (set per model)
The file has few faithful summaries (118), so the 5% threshold rests on about six of them. Every interval therefore
comes from 2,000 bootstrap resamples of ARTICLES in which the threshold is set again on the resampled faithful
summaries, so the interval includes the uncertainty of the threshold. The AUC does not depend on a threshold.
Comparisons: difference between two runs (measure averaged over seeds), same bootstrap.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CSV = os.environ.get("EVAL_CSV", os.path.join(HERE, "..", "..", "..", "thesisdatasets", "finetune_datasets",
                                              "4_verifier_retrain_sparse_errors", "eval_sparse_heldout.csv"))
PREFIX = "retrain"
COMPARISONS = [("R2", "R0", "single_all"), ("R2", "R0", "hebrew_specific"), ("R2", "R0", "generic"), ("R2", "released", "single_all"),
               ("R1", "R0", "single_all"), ("R3", "R0", "single_all"), ("R2", "R1", "single_all"), ("R2", "R3", "single_all")]
MORPH = {"construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors", "specificity_shift_errors",
         "verb_tense_swap", "verb_gender_swap", "noun_gender_swap", "idiom_collocation_corruption",
         "morphological_connective_confusion", "directional_preposition_swap", "homographic_gender_errors"}
NBOOT = int(os.environ.get("NBOOT", 2000))

d = pd.read_csv(CSV).reset_index(names="row")
single = (d.neg_type == "single").values
G = {"hebrew_specific": single & d.error_types.isin(MORPH).values,
     "hebrew_specific_no_construct": single & d.error_types.isin(MORPH - {"construct_state_confusion"}).values,
     "generic": single & ~d.error_types.isin(MORPH | {"sentence_negation"}).values,
     "negation": single & (d.error_types == "sentence_negation").values,
     "single_all": single, "k2": (d.neg_type == "k2").values, "k3": (d.neg_type == "k3").values}
faithful = (d.label == "entailment").values

def auc(pos, neg):
    """P(score of a faithful summary > score of an unfaithful one), ties count half."""
    if not len(pos) or not len(neg): return np.nan
    r = rankdata(np.r_[pos, neg]); return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
def measure(p, ii, sel, kind):
    f = ii[faithful[ii]]; g = ii[sel[ii]]
    if not len(f) or not len(g): return np.nan
    return auc(p[f], p[g]) if kind == "auc" else float((p[g] < np.quantile(p[f], 0.05)).mean())
docs = d.doc_id.astype(str).values; uniq = np.unique(docs); idx = {u: np.where(docs == u)[0] for u in uniq}
rng = np.random.default_rng(13); BOOT = [np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(NBOOT)]
ALL = np.arange(len(d))
def over_seeds(ps, ii, sel, kind): return float(np.mean([measure(p, ii, sel, kind) for p in ps]))
def interval(fn):
    v = np.array([fn(ii) for ii in BOOT]); v = v[~np.isnan(v)]; return np.percentile(v, [2.5, 97.5])

rows, P = [], {}
for f in sorted(glob.glob(os.path.join(RES, "scores", f"sparse_eval_{PREFIX}_*.jsonl"))):
    m = re.search(PREFIX + r"_(.+)_seed(\d+)\.jsonl$", f)
    run, seed = m.group(1), int(m.group(2))
    p = d.row.map({r["row"]: r["p"] for r in map(json.loads, open(f))})
    if p.isna().any():
        print(f"skipping {os.path.basename(f)}: {int(p.isna().sum())} rows not scored"); continue
    p = p.values; P.setdefault(run, []).append(p)
    r = dict(run=run, seed=seed, threshold=float(np.quantile(p[faithful], 0.05)), n_faithful=int(faithful.sum()))
    for k, sel in G.items():
        r[k] = measure(p, ALL, sel, "rate"); r[f"auc_{k}"] = measure(p, ALL, sel, "auc"); r[f"n_{k}"] = int(sel.sum())
    r["flagged_at_0.5_single"] = float((p[single] < 0.5).mean())
    rows.append(r)
if not rows:
    raise SystemExit("no score files in results/scores yet")
t = pd.DataFrame(rows).sort_values(["run", "seed"]); t.to_csv(os.path.join(RES, f"{PREFIX}_results.csv"), index=False)

out = [f"# {PREFIX.capitalize()} results", "", f"Evaluation file: `{os.path.basename(CSV)}` ({int(faithful.sum())} faithful summaries; "
       + ", ".join(f"{k} n={int(s.sum())}" for k, s in G.items()) + ").",
       "Intervals: 95%, bootstrap over articles; for flagged rates the 5% threshold is set again in every resample.", ""]
for kind, title, pre in [("auc", "AUC against the faithful summaries (threshold-free)", "auc_"), ("rate", "Flagged rate at 5% false alarms", "")]:
    out += [f"## {title}", "", "Mean over seeds, 95% interval in brackets, range over seeds in parentheses when there is more than one.", "",
            "| run | seeds | " + " | ".join(G) + " |", "|---|---|" + "---|" * len(G)]
    for run, g in t.groupby("run"):
        cells = []
        for k, sel in G.items():
            lo, hi = interval(lambda ii: over_seeds(P[run], ii, sel, kind))
            c = f"{g[pre + k].mean():.3f} [{lo:.3f}, {hi:.3f}]"
            if len(g) > 1: c += f" ({g[pre + k].min():.3f}-{g[pre + k].max():.3f})"
            cells.append(c)
        out.append(f"| {run} | {len(g)} | " + " | ".join(cells) + " |")
    out.append("")
out += ["## Planned comparisons (difference between two runs)", "",
        "| comparison | group | AUC difference | 95% interval | flagged-rate difference | 95% interval | seeds |", "|---|---|---|---|---|---|---|"]
for a, b, k in COMPARISONS:
    if a not in P or b not in P: continue
    cell = []
    for kind in ("auc", "rate"):
        fn = lambda ii: over_seeds(P[a], ii, G[k], kind) - over_seeds(P[b], ii, G[k], kind)
        lo, hi = interval(fn); cell += [f"{fn(ALL):+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"]
    out.append(f"| {a} minus {b} | {k} | " + " | ".join(cell) + f" | {len(P[a])} vs {len(P[b])} |")
open(os.path.join(RES, f"{PREFIX}_summary.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
