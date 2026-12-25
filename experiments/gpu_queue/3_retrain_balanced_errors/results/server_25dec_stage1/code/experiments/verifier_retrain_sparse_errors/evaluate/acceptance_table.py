"""Acceptance table: every test of the README, released verifier beside each retrained run (mean over seeds).

Inputs in ../results/scores, written by run_evaluation.sh:
  retrain_bench_<run>_seed<s>.jsonl            benchmark scores (uid, p)
  k_sensitivity_summary_retrain_v2_<run>_seed<s>.csv, two_sources_summary_retrain_v2_<run>_seed<s>.csv
  acceptance_retrain_v2_<run>_seed<s>.json        article dependence and real erroneous summaries
  ../retrain_v2_results.csv                     held-out file with 1-4 errors (collect_results.py)
Released values are read from paper/results/eval (scores.csv, k_sensitivity_summary.csv, two_sources_summary.csv,
summary_only.csv) so the two columns come from the same scripts.
Outputs: ../results/acceptance_results.csv (one line per run and seed), ../results/acceptance_summary.md
"""
import glob, json, os, re, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); REHEARSAL = bool(os.environ.get("RESULTS_DIR")) and os.path.abspath(os.environ["RESULTS_DIR"]) != os.path.abspath(os.path.join(HERE, "..", "results")); RES = os.environ.get("RESULTS_DIR") or os.path.join(HERE, "..", "results"); SC = os.path.join(RES, "scores")
EVAL = os.path.join(HERE, "..", "..", "..", "paper", "results", "eval"); sys.path.insert(0, EVAL)
import run_eval as R
b = R.load_bench()[["uid", "part", "y", "method"]]
def bench(p):
    m = b.merge(p, on="uid"); o = {}
    for part, k in [("MAFAT-Aug", "injected"), ("mFACT-He", "natural")]:
        x = m[m.part == part]; o[f"auc_{k}"] = roc_auc_score(x.y, x.p) if len(x) == (b.part == part).sum() else np.nan
    rw = m[(m.part == "MAFAT-Aug") & (m.y == 1)]; o["false_alarms_faithful"] = float((rw.p < 0.5).mean()) if len(rw) else np.nan
    return o
def k1(f): s = pd.read_csv(f); return float(s[(s.set == "all articles") & (s.version == "k1")].flagged_5fa.iloc[0])
def two(f): s = pd.read_csv(f); return float(s[s.set == "all"].auc_supported_vs_contradicted.iloc[0])
# name, key, target text, pass test
TESTS = [("Benchmark AUC, Injected", "auc_injected", "at least 0.98", lambda v: v >= 0.98),
         ("Benchmark AUC, Natural", "auc_natural", "at least 0.98", lambda v: v >= 0.98),
         ("Flagged at one edit, 5% false alarms", "k1", "at least 0.50", lambda v: v >= 0.50),
         ("Same summary, two sources (AUC)", "two_sources_auc", "at least 0.75", lambda v: v >= 0.75),
         ("Injected AUC with the wrong article (600 pairs)", "wrong_article_auc", "near 0.5", None),
         ("Injected AUC with no article (600 pairs)", "no_article_auc", "reported", None),
         ("Real erroneous summaries flagged, all 333", "real_all", "reported", None),
         ("Real erroneous summaries flagged, newer models (68)", "real_newer", "reported", None),
         ("88 real pairs: erroneous summary scored below its correction by more than 0.05", "real_pairs_005", "reported", None),
         ("88 real pairs: erroneous summary scored below its correction (any margin)", "real_pairs_any", "0.5 = chance", None),
         ("False alarms on faithful Injected summaries (threshold 0.5)", "false_alarms_faithful", "at most 0.05", lambda v: v <= 0.05),
         ("Held-out articles, 1-4 errors: copy scored below its own original by more than 0.05", "pm_all", "above the released model", None),
         ("  one error", "pm_k1", "reported", None), ("  two errors", "pm_k2", "reported", None), ("  three errors", "pm_k3", "reported", None),
         ("  four errors", "pm_k4", "reported", None), ("  one error, Hebrew-specific families", "pm_hebrew_specific", "reported", None),
         ("  paired AUC, 1-4 errors", "pauc_all", "reported", None)]
rel = bench(pd.read_csv(os.path.join(EVAL, "scores.csv"))[["uid", "MorphEvalHeb"]].rename(columns={"MorphEvalHeb": "p"}))
so = pd.read_csv(os.path.join(EVAL, "summary_only.csv")); so = so[(so.part == "Injected") & (so.scope == "mismatch sample")].set_index("article").auc
rel.update(k1=k1(os.path.join(EVAL, "k_sensitivity_summary.csv")), two_sources_auc=two(os.path.join(EVAL, "two_sources_summary.csv")),
           wrong_article_auc=float(so["mismatch"]), no_article_auc=float(so["empty"]), real_all=25 / 333, real_newer=1 / 68)
if os.path.exists(os.path.join(EVAL, "acceptance_released.json")):      # written by: python paper/results/eval/exp_acceptance_tests.py (no VERIFIER_MODEL)
    _a = json.load(open(os.path.join(EVAL, "acceptance_released.json")))
    if "real_pairs_n" in _a: rel.update(real_pairs_005=_a["real_pairs_error_below_correction_005"], real_pairs_any=_a["real_pairs_error_below_correction"])
held = pd.read_csv(os.path.join(RES, "retrain_v2_results.csv")) if os.path.exists(os.path.join(RES, "retrain_v2_results.csv")) else pd.DataFrame(columns=["run", "seed"])
rows = [dict(run="released", seed=0, **rel)]
for f in sorted(glob.glob(os.path.join(SC, "sparse_eval_retrain_v2_*_seed*.jsonl"))):
    m = re.search(r"^sparse_eval_retrain_v2_(.+)_seed(\d+)\.jsonl$", os.path.basename(f)); run, seed = m.group(1), int(m.group(2)); tag = f"retrain_v2_{run}_seed{seed}"
    if run == "released": continue
    r = dict(run=run, seed=seed); g = lambda n: os.path.join(SC, n)
    if os.path.exists(g(f"retrain_bench_{run}_seed{seed}.jsonl")): r.update(bench(pd.DataFrame(map(json.loads, open(g(f"retrain_bench_{run}_seed{seed}.jsonl")))).drop_duplicates("uid")))
    if os.path.exists(g(f"k_sensitivity_summary_{tag}.csv")): r["k1"] = k1(g(f"k_sensitivity_summary_{tag}.csv"))
    if os.path.exists(g(f"two_sources_summary_{tag}.csv")): r["two_sources_auc"] = two(g(f"two_sources_summary_{tag}.csv"))
    if os.path.exists(g(f"acceptance_{tag}.json")):
        a = json.load(open(g(f"acceptance_{tag}.json")))
        r.update(wrong_article_auc=a["injected_auc_mismatch_article"], no_article_auc=a["injected_auc_empty_article"], real_all=a["real_flagged_all"], real_newer=a["real_flagged_newer"])
        if "real_pairs_n" in a: r.update(real_pairs_005=a["real_pairs_error_below_correction_005"], real_pairs_any=a["real_pairs_error_below_correction"])
    rows.append(r)
t = pd.DataFrame(rows)
HK = ["pm_all", "pm_k1", "pm_k2", "pm_k3", "pm_k4", "pm_hebrew_specific", "pauc_all"]
if len(held): t = t.merge(held[["run", "seed"] + [c for c in HK if c in held]], on=["run", "seed"], how="left")
t.to_csv(os.path.join(RES, "acceptance_results.csv"), index=False)
runs = [r for r in t.run.unique()]
out = ["# Acceptance tests", "", "Mean over seeds; range in parentheses when there is more than one seed. Empty cell: not scored yet.",
       "A difference from the released model counts only if it is larger than the R0 difference (R0 = released data, new seed).", "",
       "| Test | Target | " + " | ".join(f"{r} ({int((t.run == r).sum())})" if r != "released" else r for r in runs) + " |", "|---|---|" + "---|" * len(runs)]
for name, key, target, ok in TESTS:
    cells = []
    for r in runs:
        v = t[t.run == r][key].dropna().astype(float) if key in t else pd.Series(dtype=float)
        if not len(v): cells.append(""); continue
        c = f"{v.mean():.3f}" + (f" ({v.min():.3f}-{v.max():.3f})" if len(v) > 1 else "")
        if ok: c += " pass" if ok(v.mean()) else " fail"
        cells.append(c)
    out.append(f"| {name} | {target} | " + " | ".join(cells) + " |")
open(os.path.join(RES, "acceptance_summary.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
