"""Tables of experiment 14 from the run folders (only runs with a `done` file). Usage: aggregate.py <outputs folder>
Every number is the mean over the seeds of an arm, with the per-seed values in brackets."""
import sys, os, re, json, glob, numpy as np, pandas as pd
root = sys.argv[1]; runs = {}
for d in sorted(glob.glob(root + "/*/")):
    n = os.path.basename(d.rstrip("/"))
    if not os.path.exists(d + "done") or not os.path.exists(d + "log.jsonl"): continue
    arm = re.sub(r"_seed\d+$", "", n); runs.setdefault(arm, []).append((d, json.loads(open(d + "log.jsonl").read().strip().split("\n")[-1])))
def get(r, path):
    for k in path:
        if not isinstance(r, dict) or k not in r: return None
        r = r[k]
    return r
def cell(arm, path, pct=False):
    v = [x for x in (get(r, path) for _, r in runs[arm]) if x is not None]
    if not v: return "--"
    if all(isinstance(x, int) for x in v): return str(v[0])
    f = (lambda x: f"{100 * x:.0f}%") if pct else (lambda x: f"{x:.3f}")
    return f(float(np.mean(v))) + (" (" + ", ".join(f(x) for x in v) + ")" if len(v) > 1 else "")
def table(title, cols, arms=None, note=""):
    arms = [a for a in (arms or sorted(runs)) if a in runs and any(get(r, c[1]) is not None for _, r in runs[a] for c in cols)]
    if not arms: return
    print(f"\n## {title}\n" + (note + "\n" if note else "") + "\n| arm | runs | " + " | ".join(c[0] for c in cols) + " |\n|---|---|" + "---|" * len(cols))
    for a in arms: print(f"| {a} | {len(runs[a])} | " + " | ".join(cell(a, c[1], len(c) > 2) for c in cols) + " |")
print(f"# Experiment 14 results ({root})\n\nRuns found: " + ", ".join(f"{a} x{len(v)}" for a, v in sorted(runs.items())))
table("1. Identical input: all 179 real pairs, one shared evidence passage for both versions",
      [("AUC all", ["xreal_shared", "all", "auc"]), ("AUC first 92", ["xreal_shared", "first", "auc"]), ("AUC new 87", ["xreal_shared", "new", "auc"]), ("erroneous flagged", ["xreal_shared", "all", "err_flagged"], 1), ("corrected flagged", ["xreal_shared", "all", "cor_flagged"], 1), ("erroneous ranked lower", ["xreal_shared", "all", "ranked"], 1)],
      note="Reference (each version with its own evidence): the `real_all` and `real_new` entries of the same runs, in the results of experiment 13.")
table("2. Structured test with converse relations (constructions absent from training)",
      [("AUC all", ["xtest_structured_ood", "all", "two_sources_auc"])] + [(f"AUC {k}", ["xtest_structured_ood", k, "two_sources_auc"]) for k in ("converse", "embedded", "lexical_conflict", "combined")] + [("verdict reverses", ["xtest_structured_ood", "all", "preference_reverses"], 1), ("4 of 4 right", ["xtest_structured_ood", "all", "all_four_right"], 1)])
table("1b. Both versions rewritten by the same LLM (same writing style on both sides)",
      [("AUC all pairs", ["xreal_symmetric", "all", "auc"]), ("AUC, difference kept", ["xreal_symmetric_kept", "all", "auc"]), ("pairs kept", ["xreal_symmetric_kept", "all", "n"]), ("erroneous flagged", ["xreal_symmetric_kept", "all", "err_flagged"], 1), ("corrected flagged", ["xreal_symmetric_kept", "all", "cor_flagged"], 1)],
      note="Compare with the AUC of the same run on the original sentences (table 6).")
table("3b. Edited evidence on real errors, both passages rewritten in other words",
      [("verdict reverses, all", ["xtest_real_edited_reworded", "all", "preference_reverses"], 1), ("items", ["xtest_real_edited_reworded", "all", "n"]), ("decisive words no longer verbatim", ["xtest_real_edited_reworded", "reworded", "preference_reverses"], 1), ("items ", ["xtest_real_edited_reworded", "reworded", "n"]), ("still verbatim", ["xtest_real_edited_reworded", "verbatim", "preference_reverses"], 1)])
table("1c. Evidence conditions on the 179 real pairs (both versions read the same passage)",
      [(k, [f"xreal_{k}", "all", "auc"]) for k in ("shared", "ev_corrected", "ev_erroneous", "union", "forced", "unrelated", "none")],
      note="AUC. `unrelated` and `none` are controls: with no relevant source the AUC should fall to about 0.5.")
# strict evidence reversal on every edited-evidence test, from the per-item files: right under BOTH passages, also with a margin of 0.05
rows = []
for a, v in sorted(runs.items()):
    for t in ("real_four_row", "xtest_real_edited_forced", "xtest_real_edited_llm", "xtest_real_edited_reworded", "xtest_structured_ood"):
        per = []
        for d, _ in v:
            f = sorted(glob.glob(d + t + "_step*.csv"))
            if f:
                x = pd.read_csv(f[-1])
                if "a" in x: per.append(((x.a > x.b) & (x.c > x.d)).mean()); m = ((x.a - x.b > .05) & (x.c - x.d > .05)).mean(); per[-1] = (per[-1], m, len(x))
        if per: p = np.array(per, float); rows.append(f"| {a} | {t} | {int(p[0, 2])} | {100 * p[:, 0].mean():.0f}% | {100 * p[:, 1].mean():.0f}% |")
if rows: print("\n## 3c. Correct evidence reversal on every edited-evidence test\nRight under both passages: (E, corrected) above (E, erroneous) AND (E', erroneous) above (E', corrected); second column with a margin of 0.05.\n\n| arm | test | items | correct reversal | with margin 0.05 |\n|---|---|---|---|---|\n" + "\n".join(rows))
FX = [("fx_g2n", "no", "no", "no"), ("fx_h2n", "yes", "no", "no"), ("fx_g4n", "no", "yes", "no"), ("fx_h4n", "yes", "yes", "no"), ("fx_g2c", "no", "no", "yes"), ("fx_h2c", "yes", "no", "yes"), ("fx_g4c", "no", "yes", "yes"), ("fx_h4c", "yes", "yes", "yes")]
rows = [f"| {h} | {c} | {k} | {cell(a, ['val_quads_distinct', 'same_sentence_two_sources_auc'])} | {cell(a, ['val_quads_distinct', 'auc_hebrew_specific_edits'])} | {cell(a, ['real_all', 'auc'])} | {cell(a, ['real_new', 'all', 'auc'])} | {cell(a, ['misleading_overlap', 'all', 'two_sources_auc'])} | {cell(a, ['role_swap', 'all', 'two_sources_auc'])} | {cell(a, ['val_pairs', 'auc'])} |" for a, h, c, k in FX if a in runs]
if rows: print("\n## 7. Factorial: which training ingredient moves which ability\n\n| Hebrew-specific errors | counterfactual rows | control items | two sources | two sources, Hebrew edits | real first 92 | real new 87 | distractor test | same-words test | injected sentences |\n|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
# 3. edited evidence on real errors, by source, from the per-item files
pc = lambda v: "--" if np.isnan(v).all() else f"{100 * np.nanmean(v):.0f}%"
rows = []
for a, v in sorted(runs.items()):
    per = []
    for d, _ in v:
        f = sorted(glob.glob(d + "real_four_row_step*.csv"))
        if f:
            x = pd.read_csv(f[-1])
            if "a" not in x: continue
            x["rev"] = (x.a > x.b) & (x.c > x.d); per.append((x.rev.mean(), x[x.source == "first"].rev.mean() if "source" in x else np.nan, x[x.source == "new"].rev.mean() if "source" in x else np.nan, len(x)))
    if per: p = np.array(per, float); rows.append(f"| {a} | {len(per)} | {int(p[0, 3])} | {100 * p[:, 0].mean():.0f}% ({', '.join(f'{100 * x:.0f}%' for x in p[:, 0])}) | {pc(p[:, 1])} | {pc(p[:, 2])} |")
if rows: print("\n## 3. Real errors with the evidence edited to support the erroneous sentence\nShare of items where the verdict follows the evidence under both passages.\n\n| arm | runs | items | verdict reverses | first errors | newer errors |\n|---|---|---|---|---|---|\n" + "\n".join(rows))
# 4. control kinds left out of training
KIND = dict(agent_patient=("role_swap", "agent_patient"), direction_prefix=("role_swap", "direction_prefix"), gender_pronoun=("role_swap", "gender_pronoun"), negation=("role_swap", "negation"), number=("role_swap", "number"), tense=("role_swap", "tense"),
            mis_gender=("misleading_overlap", "gender"), mis_tense=("misleading_overlap", "tense"), mis_number=("misleading_overlap", "number"), mis_negation=("misleading_overlap", "negation"))
rows = []
for k, (t, kk) in KIND.items():
    a = f"clean_robust_wo_{k}"
    if a in runs: rows.append(f"| {k} | {t} / {kk} | {cell(a, [t, kk, 'two_sources_auc'])} | {cell('clean_robust', [t, kk, 'two_sources_auc']) if 'clean_robust' in runs else '--'} | {cell('clean_cj', [t, kk, 'two_sources_auc']) if 'clean_cj' in runs else '--'} | {cell(a, [t, 'all', 'two_sources_auc'])} |")
if rows: print("\n## 4. Control kinds left out of training\nAUC on the test items of a kind when no control item of that kind was in training.\n\n| kind left out | test / kind | AUC, kind left out | AUC, all kinds trained | AUC, no control items | AUC on the whole test |\n|---|---|---|---|---|---|\n" + "\n".join(rows))
# 5. Hebrew-specific families left out of injected training
FAM = dict(gender="gender", tense="tense", root="root_pattern", pronoun="pronoun_suffix", construct="construct", direction="prefix")
rows = []
for f, t in FAM.items():
    a = f"clean_without_{f}"
    if a in runs: rows.append(f"| {f} | {t} | {get(runs[a][0][1], ['single_edit', t, 'n'])} | {cell(a, ['single_edit', t, 'edited_flagged'], 1)} | {cell('clean_fam_both', ['single_edit', t, 'edited_flagged'], 1) if 'clean_fam_both' in runs else '--'} | {cell('clean_fam_generic', ['single_edit', t, 'edited_flagged'], 1) if 'clean_fam_generic' in runs else '--'} | {cell(a, ['single_edit', t, 'auc'])} | {cell('clean_fam_both', ['single_edit', t, 'auc']) if 'clean_fam_both' in runs else '--'} |")
if rows: print("\n## 5. Hebrew-specific families left out of the injected training\nOne-word edits of the family: share flagged and AUC, when the family was not in training, when it was, and with generic errors only.\n\n| family left out | test family | items | flagged, left out | flagged, trained | flagged, generic only | AUC, left out | AUC, trained |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(rows))
table("6. Real pairs and source dependence of the same runs (each version with its own evidence)",
      [("two sources", ["val_quads_distinct", "same_sentence_two_sources_auc"]), ("real first 92", ["real_all", "auc"]), ("real new 87", ["real_new", "all", "auc"]), ("same-words test", ["role_swap", "all", "two_sources_auc"]), ("distractor test", ["misleading_overlap", "all", "two_sources_auc"])])
