"""Build the result tables of the second design from the row scores in ../results/scores.

Inputs : ../results/scores/sparse_eval_<PREFIX>_<run>_seed<seed>.jsonl   one line per row of the evaluation file: row, p
         ../results/scores/test_predictions_<PREFIX>_<run>_seed<seed>.csv the training script's predictions on the
                                                                          released test split (optional)
         eval_balanced_heldout.csv (override with EVAL_CSV): faithful summaries and their copies with 1-4 errors
Outputs: ../results/<PREFIX>_results.csv, ../results/<PREFIX>_summary.md, and ../finetune/STAGE1_PASSED when the
         stage-1 model meets the pass criteria.

PRIMARY MEASURE, paired: each erroneous summary is compared with the faithful summary it was made from, same article.
  pm_<group>    share of pairs in which the copy's P(faithful) is lower than its original's by more than 0.05
  pauc_<group>  AUC of the originals against their copies
A model that scores by article and ignores the error gets pm = 0 and pauc = 0.5, whatever its other numbers are
(the failed runs of 23 Dec). Secondary, unpaired: auc_<group> (against all faithful summaries of the file) and
rate_<group> (flagged at the threshold giving 5% false alarms on them).
Groups: k1, k2, k3, k4 (number of errors), all, and within k1: hebrew_specific, generic (no negation), negation.
Intervals: 95%, 2,000 bootstrap resamples of articles.
"""
import glob, json, os, re
import numpy as np, pandas as pd
from scipy.stats import rankdata
HERE = os.path.dirname(os.path.abspath(__file__)); REHEARSAL = bool(os.environ.get("RESULTS_DIR")) and os.path.abspath(os.environ["RESULTS_DIR"]) != os.path.abspath(os.path.join(HERE, "..", "results")); RES = os.environ.get("RESULTS_DIR") or os.path.join(HERE, "..", "results"); REPO = os.path.join(HERE, "..", "..", "..")
DATA = os.path.join(REPO, "thesisdatasets", "finetune_datasets")
CSV = os.environ.get("EVAL_CSV", os.path.join(DATA, "6_verifier_retrain_balanced_errors", "eval_balanced_heldout.csv"))
PREFIX = "retrain_v2"; STAGE1 = ("B1", 42)
MIN_TEST_AUC, MIN_PM_GAIN = 0.95, 0.10        # provisional pass criteria, fixed on 23 Dec before any v2 run
COMPARISONS = [("B1", "released", "all"), ("B1", "released", "k1"), ("B1", "released", "k2"), ("B1", "released", "k3"), ("B1", "released", "k4"),
               ("B1", "released", "hebrew_specific"), ("B2", "B1", "all")]
# arm against arm, for the experiments of experiments/gpu_queue (a pair is skipped when one of its runs is missing)
for _a, _b in [("PA2", "PA1"), ("PA3", "PA1"), ("PA3", "PA2"), ("SPW", "SCE"), ("SPWF", "SPW"), ("STKPWF", "SPWF"), ("CPWF", "SPWF"), ("PWF", "PW"), ("TKPW", "PW"), ("CI", "CJ")]:
    COMPARISONS += [(_a, _b, _g) for _g in ("hebrew_specific", "generic", "all_no_negation", "k1_no_negation")]
MORPH = {"construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors", "specificity_shift_errors",
         "verb_tense_swap", "verb_gender_swap", "noun_gender_swap", "idiom_collocation_corruption",
         "morphological_connective_confusion", "directional_preposition_swap", "homographic_gender_errors"}
NBOOT = int(os.environ.get("NBOOT", 2000)); MARGIN = 0.05

d = pd.read_csv(CSV).reset_index(names="row"); d["neg_type"] = d.neg_type.replace({"single": "k1"})
faithful = (d.label == "entailment").values
pos = {(a, b): i for a, b, i in zip(d.doc_id[faithful], d.hypothesis[faithful], d.row[faithful])}
orig = np.array([pos.get((a, b), -1) if not f else -1 for a, b, f in zip(d.doc_id, d.original_hypothesis, faithful)])
k1 = (d.neg_type == "k1").values; morph = d.error_types.isin(MORPH).values; negation = (d.error_types == "sentence_negation").values
G = {**{f"k{k}": (d.neg_type == f"k{k}").values for k in (1, 2, 3, 4)}, "all": d.neg_type.isin(["k1", "k2", "k3", "k4"]).values,
     "hebrew_specific": k1 & morph, "generic": k1 & ~morph & ~negation, "negation": k1 & negation,
     # Inserted negation can be spotted without the article: a summary-only n-gram classifier scores the copy below its
     # original in 75% of one-error negation pairs, against 6% (generic) and 2% (Hebrew-specific). So the groups
     # without negation are the ones that show whether a model compares the summary with the article.
     "all_no_negation": d.neg_type.isin(["k1", "k2", "k3", "k4"]).values & ~d.error_types.astype(str).str.contains("sentence_negation").values,
     "k1_no_negation": k1 & ~negation}
G = {k: v & (orig >= 0) for k, v in G.items() if (v & (orig >= 0)).sum() >= 5}

def auc(a, b):
    if not len(a) or not len(b): return np.nan
    r = rankdata(np.r_[a, b]); return float((r[:len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))
def measure(p, ii, sel, kind):
    g = ii[sel[ii]]
    if not len(g): return np.nan
    if kind == "pm": return float(np.mean(p[orig[g]] - p[g] > MARGIN))
    if kind == "pauc": return auc(p[orig[g]], p[g])
    f = ii[faithful[ii]]
    if not len(f): return np.nan
    return auc(p[f], p[g]) if kind == "auc" else float((p[g] < np.quantile(p[f], 0.05)).mean())
docs = d.doc_id.astype(str).values; uniq = np.unique(docs); idx = {u: np.where(docs == u)[0] for u in uniq}
rng = np.random.default_rng(13); BOOT = [np.concatenate([idx[u] for u in rng.choice(uniq, len(uniq))]) for _ in range(NBOOT)]; ALL = np.arange(len(d))
over = lambda ps, ii, sel, kind: float(np.mean([measure(p, ii, sel, kind) for p in ps]))
def interval(fn):
    v = np.array([fn(ii) for ii in BOOT]); v = v[~np.isnan(v)]; return np.percentile(v, [2.5, 97.5])
test = pd.read_csv(os.path.join(DATA, "1_binary_verifier_RELEASED_041225", "test.csv"), usecols=["label", "source"])
def injected_test_auc(run, seed):
    f = os.path.join(RES, "scores", f"test_predictions_{PREFIX}_{run}_seed{seed}.csv")
    if not os.path.exists(f): return np.nan
    q = pd.read_csv(f)
    if len(q) != len(test): return np.nan
    m = test.source.notna().values; y = (test.label == "entailment").values
    return auc(q.prob_entailment.values[m & y], q.prob_entailment.values[m & ~y])

rows, P = [], {}
for f in sorted(glob.glob(os.path.join(RES, "scores", f"sparse_eval_{PREFIX}_*.jsonl"))):
    m = re.search(r"^sparse_eval_" + PREFIX + r"_(.+)_seed(\d+)\.jsonl$", os.path.basename(f)); run, seed = m.group(1), int(m.group(2))
    p = d.row.map({r["row"]: r["p"] for r in map(json.loads, open(f))})
    if p.isna().any():
        print(f"skipping {os.path.basename(f)}: {int(p.isna().sum())} rows not scored"); continue
    p = p.values; P.setdefault(run, []).append(p)
    r = dict(run=run, seed=seed, n_faithful=int(faithful.sum()), injected_test_auc=injected_test_auc(run, seed),
             article_share_of_variance=float(1 - pd.Series(p).groupby(docs).transform(lambda v: v - v.mean()).pow(2).sum() / max(1e-12, ((p - p.mean()) ** 2).sum())))
    for k, sel in G.items():
        r.update({f"{kind}_{k}": measure(p, ALL, sel, kind) for kind in ("pm", "pauc", "auc", "rate")}); r[f"n_{k}"] = int(sel.sum())
    rows.append(r)
if not rows: raise SystemExit("no score files in results/scores yet")
t = pd.DataFrame(rows).sort_values(["run", "seed"]); t.to_csv(os.path.join(RES, f"{PREFIX}_results.csv"), index=False)

out = [f"# {PREFIX}: results on held-out articles", "", f"Evaluation file: `{os.path.basename(CSV)}`: {int(faithful.sum())} faithful summaries; pairs per group: "
       + ", ".join(f"{k} {int(s.sum())}" for k, s in G.items()) + ".", "Mean over seeds; 95% interval over articles in brackets; range over seeds in parentheses.", ""]
for kind, title in [("pm", "Primary: copy scored lower than its own original by more than 0.05 (share of pairs)"), ("pauc", "Paired AUC, originals against their copies"),
                    ("auc", "Secondary, unpaired: AUC against all faithful summaries"), ("rate", "Secondary, unpaired: flagged at 5% false alarms")]:
    out += [f"## {title}", "", "| run | seeds | " + " | ".join(G) + " |", "|---|---|" + "---|" * len(G)]
    for run, g in t.groupby("run"):
        cells = []
        for k, sel in G.items():
            c = f"{g[f'{kind}_{k}'].mean():.3f}"
            if kind in ("pm", "pauc"):
                lo, hi = interval(lambda ii: over(P[run], ii, sel, kind)); c += f" [{lo:.3f}, {hi:.3f}]"
            if len(g) > 1: c += f" ({g[f'{kind}_{k}'].min():.3f}-{g[f'{kind}_{k}'].max():.3f})"
            cells.append(c)
        out.append(f"| {run} | {len(g)} | " + " | ".join(cells) + " |")
    out.append("")
out += ["## Sanity checks per model", "", "| run | seed | AUC on the Hebrew-article part of the released test split | share of score variance explained by the article alone |", "|---|---|---|---|"]
out += [f"| {r.run} | {r.seed} | {r.injected_test_auc:.3f} | {r.article_share_of_variance:.3f} |" for r in t.itertuples()]
out += ["", "## Planned comparisons (difference between two runs)", "", "| comparison | group | difference in primary measure | 95% interval | paired-AUC difference | 95% interval | seeds |", "|---|---|---|---|---|---|---|"]
# every other run against the released verifier too (runs of experiments/gpu_queue: R0-R3, PW, TK, ...)
COMPARISONS = COMPARISONS + [(a, "released", k) for a in sorted(P) if a != "released" for k in ("all_no_negation", "k1_no_negation", "hebrew_specific", "all") if (a, "released", k) not in COMPARISONS]
for a, b, k in COMPARISONS:
    if a not in P or b not in P or k not in G: continue
    cell = []
    for kind in ("pm", "pauc"):
        fn = lambda ii: over(P[a], ii, G[k], kind) - over(P[b], ii, G[k], kind); lo, hi = interval(fn); cell += [f"{fn(ALL):+.3f}", f"[{lo:+.3f}, {hi:+.3f}]"]
    out.append(f"| {a} minus {b} | {k} | " + " | ".join(cell) + f" | {len(P[a])} vs {len(P[b])} |")
# ---- stage 1 verdict
s1 = t[(t.run == STAGE1[0]) & (t.seed == STAGE1[1])]; rel = t[t.run == "released"]
out += ["", f"## Stage 1 ({STAGE1[0]} seed {STAGE1[1]})", ""]
flag = os.path.join(HERE, "..", "finetune", "STAGE1_PASSED")
if len(s1) and len(rel):
    s, r0 = s1.iloc[0], rel.iloc[0]
    checks = [(f"not collapsed: AUC on the Hebrew-article test part at least {MIN_TEST_AUC}", s.injected_test_auc >= MIN_TEST_AUC, f"{s.injected_test_auc:.3f}"),
              (f"sees the error: primary measure on all pairs without inserted negation at least {MIN_PM_GAIN} above the released verifier ({r0.pm_all_no_negation:.3f})", s.pm_all_no_negation >= r0.pm_all_no_negation + MIN_PM_GAIN, f"{s.pm_all_no_negation:.3f}"),
              ("not article-only: article explains less than 90% of the score variance", s.article_share_of_variance < 0.90, f"{s.article_share_of_variance:.3f}")]
    if MIN_TEST_AUC <= 0: checks = checks[1:]
    out += ["| criterion | value | result |", "|---|---|---|"] + [f"| {c} | {v} | {'pass' if ok else 'FAIL'} |" for c, ok, v in checks]
    passed = all(bool(ok) for _, ok, _ in checks)
    out.append(""); out.append("**Stage 1 passed: the other runs may start.**" if passed else "**Stage 1 failed: do not start the other runs.**")
    if passed and not REHEARSAL: open(flag, "w").write(f"{STAGE1[0]} seed {STAGE1[1]} passed; see results/{PREFIX}_summary.md\n")
    elif os.path.exists(flag) and not REHEARSAL: os.remove(flag)
else:
    out.append("Not evaluated yet (needs the stage-1 model and the released verifier in results/scores).")
open(os.path.join(RES, f"{PREFIX}_summary.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
