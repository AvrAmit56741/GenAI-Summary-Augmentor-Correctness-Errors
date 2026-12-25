"""Table of every finished arm of experiment 13 on the GPU. Usage: aggregate_arms.py <outputs dir> <real_pair_reading.json>"""
import sys, os, re, glob, json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
ROOT, READING = sys.argv[1], sys.argv[2]
R = json.load(open(READING)); FAM = set(R["clear_factual"]) | set(R["language_form_in_declared_family"])      # the authors' own split, not human-checked
last = lambda d, pat: sorted(glob.glob(f"{d}/{pat}"), key=lambda x: int(re.search(r"step(\d+)", x).group(1)))[-1] if glob.glob(f"{d}/{pat}") else None
def pair_stats(x):
    if not len(x): return "--", "--", "--", "--"
    if "run" in x and x.run.nunique() > 1:      # seeds: every seed is its own model, so the AUC is the mean over seeds and not over pooled scores
        au = np.mean([roc_auc_score([1] * len(g) + [0] * len(g), list(g.cor) + list(g.err)) for _, g in x.groupby("run")])
        return (f"{100 * (x.err < .5).mean():.0f} / {100 * (x.cor < .5).mean():.0f}", f"{au:.2f}", f"{100 * (x.err < x.cor).mean():.0f}", f"{100 * np.mean([(g.err < np.quantile(g.cor, .2)).mean() for _, g in x.groupby('run')]):.0f}")
    return (f"{100 * (x.err < .5).mean():.0f} / {100 * (x.cor < .5).mean():.0f}", f"{roc_auc_score([1] * len(x) + [0] * len(x), list(x.cor) + list(x.err)):.2f}", f"{100 * (x.err < x.cor).mean():.0f}", f"{100 * (x.err < np.quantile(x.cor, .2)).mean():.0f}")
runs = {}
for d in sorted(glob.glob(f"{ROOT}/*")):
    if not os.path.exists(f"{d}/done"): continue
    name = os.path.basename(d); m = re.match(r"(.+)_(seed|fold)(\d+)$", name); arm, kind, idx = (m.group(1), m.group(2), int(m.group(3))) if m else (name, "", 0)
    runs.setdefault(arm, []).append((kind, idx, d))
CT = {}; SE = {}; RS = {}; RQ = {}; MO = {}; RN = {}
print("| Arm | Runs | Two sources AUC | Pairs: err / corr flagged | Pairs AUC | Err below corr | Err flagged when 20% of corr are | In families (47) | Outside (41) | Sentences: err / other flagged | Sentences AUC |"); print("|---|---|---|---|---|---|---|---|---|---|---|")
for arm, rr in runs.items():
    two, P, S = [], [], []
    for kind, idx, d in rr:
        lg = [json.loads(l) for l in open(f"{d}/log.jsonl")]; two.append(lg[-1].get("val_quads_distinct", lg[-1].get("val_quads"))["same_sentence_two_sources_auc"])
        L = lg[-1]; q = L.get("val_quads_distinct", {}); se = L.get("real_same_evidence", {}).get("evidence_of_corrected", {})
        if "evidence_only_original_above_edited_auc" in L: CT.setdefault(arm, []).append((q.get("auc_generic_edits"), q.get("auc_hebrew_specific_edits"), L["evidence_only_original_above_edited_auc"], se.get("erroneous_flagged"), se.get("corrected_flagged"), se.get("auc"), se.get("err_below_cor")))
        if "single_edit" in lg[-1]: SE.setdefault(arm, []).append(lg[-1]["single_edit"])
        if "role_swap" in lg[-1]: RS.setdefault(arm, []).append(lg[-1]["role_swap"])
        if "real_new" in lg[-1]: RN.setdefault(arm, []).append(lg[-1]["real_new"])
        if "misleading_overlap" in lg[-1]: MO.setdefault(arm, []).append(lg[-1]["misleading_overlap"])
        if "real_four_row" in lg[-1]: RQ.setdefault(arm, []).append(lg[-1]["real_four_row"])
        f = last(d, "real_scores_step*.csv")
        if f: x = pd.read_csv(f); P.append(x[x.fold == idx] if kind == "fold" else x.assign(run=idx))
        f = last(d, "real_sent_heldout_step*.csv") if kind == "fold" else last(d, "real_sent_all_step*.csv")
        if f: S.append(pd.read_csv(f).assign(run=idx))
    x = pd.concat(P) if P else pd.DataFrame(columns=["fid", "err", "cor"]); a = pair_stats(x); i = pair_stats(x[x.fid.isin(FAM)]); o = pair_stats(x[~x.fid.isin(FAM)])
    if S: s = pd.concat(S); sent = f"{100 * (s.p[s.y == 1] < .5).mean():.0f} / {100 * (s.p[s.y == 0] < .5).mean():.0f}"; sauc = f"{np.mean([roc_auc_score(g.y, -g.p) for _, g in s.groupby('run')]) if rr[0][0] == 'seed' else roc_auc_score(s.y, -s.p):.2f}"
    else: sent = sauc = "--"
    rng = f"{min(two):.2f}-{max(two):.2f}" if len(two) > 1 else f"{two[0]:.2f}"
    print(f"| {arm} | {len(rr)} {rr[0][0] or 'run'}{'s' if len(rr) > 1 else ''} | {rng} | {a[0]} | {a[1]} | {a[2]}% | {a[3]}% | {i[0]} | {o[0]} | {sent} | {sauc} |")
m = lambda v: "--" if any(x is None for x in v) else f"{np.mean(v):.2f}"
print("\n| Arm | Two sources AUC: name, number, negation edits | Two sources AUC: Hebrew-specific edits | Evidence alone (0.5 = says nothing) | Same evidence for both versions: err / corr flagged | AUC | Err below corr |\n|---|---|---|---|---|---|---|")
for arm, v in CT.items():
    c = list(zip(*v)); print(f"| {arm} | {m(c[0])} | {m(c[1])} | {m(c[2])} | {100 * np.mean(c[3]):.0f} / {100 * np.mean(c[4]):.0f} | {m(c[5])} | {100 * np.mean(c[6]):.0f}% |")
print("\nControls (means over the runs of an arm; for fold arms the real pairs include the training folds, so read them on the seed arms). Name, number and negation edits cannot break agreement in the edited evidence. Same evidence: the erroneous and the corrected sentence are both scored against the evidence of the corrected one.")
print("\nSeed arms pool their seeds (rates are means over seeds). Fold arms use, for each item, the model that did not train on its article."
      "\nErr flagged when 20% of corr are: the threshold is moved so that every row flags 20% of the corrected sentences, which makes models with different score scales comparable (the 0.5 threshold does not, especially for the untrained baselines)."
      "\nPairs: 92 sentence pairs of 88 real errors, flagged = P(supported) < 0.5. Sentences: recorded-error sentences against the other sentences of the same real summaries (before screening)."
      "\nThe split into families is the authors' own reading and has no human check.")

if SE:
    kinds = [k for k in next(iter(SE.values()))[0] if k != "all"]
    print("\nOne wrong word in a faithful sentence: share (%) of the edited / the faithful sentences flagged, by kind of edit (means over runs).\n\n| Arm | All | AUC | Edited below faithful | " + " | ".join(kinds) + " |\n|---|---|---|---|" + "---|" * len(kinds))
    f = lambda v, k: f"{100 * np.mean([x[k]['edited_flagged'] for x in v]):.0f} / {100 * np.mean([x[k]['faithful_flagged'] for x in v]):.0f}"
    for arm, v in SE.items(): print(f"| {arm} | {f(v, 'all')} | {np.mean([x['all']['auc'] for x in v]):.2f} | {100 * np.mean([x['all']['edited_below_faithful'] for x in v]):.0f}% | " + " | ".join(f(v, k) for k in kinds) + " |")

if RS:
    kinds = sorted({k for v in RS.values() for x in v for k in x if k != "all"}); mean = lambda v, k, f: np.mean([x[k][f] for x in v if k in x])
    print("\nRole swap (48 hand-written items: both passages hold the same words, only who-did-what differs). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.\n")
    print("| Arm | All | " + " | ".join(kinds) + " |"); print("|---|---|" + "---|" * len(kinds))
    for arm, v in RS.items(): print(f"| {arm} | " + " | ".join(f"{mean(v, k, 'two_sources_auc'):.2f} / {100 * mean(v, k, 'preference_reverses'):.0f}" for k in ["all"] + kinds) + " |")

if RQ:
    print("\nTwo sources on REAL errors (the evidence edited to state the erroneous sentence; means over runs).\n\n| Arm | Items | Two-sources AUC | Preference reverses | All four rows right |\n|---|---|---|---|---|")
    for arm, v in RQ.items(): print(f"| {arm} | {v[0]['n']} | {np.mean([x['two_sources_auc'] for x in v]):.2f} | {100 * np.mean([x['preference_reverses'] for x in v]):.0f}% | {100 * np.mean([x['all_four_right'] for x in v]):.0f}% |")

if MO:
    kinds = sorted({k for v in MO.values() for x in v for k in x if k != "all"}); mean = lambda v, k, f: np.mean([x[k][f] for x in v if k in x])
    print("\nMisleading overlap (48 hand-written items: the evidence says the fact in other words, and a distractor holds the word of the unsupported sentence, so word matching favours the wrong one). Two-sources AUC / share (%) of items whose preference reverses with the evidence, means over runs.\n")
    print("| Arm | " + " | ".join(["All"] + kinds) + " |"); print("|---|" + "---|" * (len(kinds) + 1))
    for arm, v in MO.items(): print(f"| {arm} | " + " | ".join(f"{mean(v, k, 'two_sources_auc'):.2f} / {100 * mean(v, k, 'preference_reverses'):.0f}" for k in ["all"] + kinds) + " |")

if RN:
    m = lambda v, k, f: np.mean([x[k][f] for x in v if k in x])
    print("\nSecond real-pair test (87 pairs from all 15 LLMs, 42 from the newer ones; corrections accepted by two blinded LLM judges). Means over runs.\n")
    print("| Arm | AUC | Erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC newer LLMs | AUC older LLMs |\n|---|---|---|---|---|---|---|")
    for arm, v in RN.items(): print(f"| {arm} | {m(v, 'all', 'auc'):.3f} | {100 * m(v, 'all', 'err_flagged'):.0f}% / {100 * m(v, 'all', 'cor_flagged'):.0f}% | {100 * m(v, 'all', 'ranked'):.0f}% | {100 * m(v, 'all', 'ranked_05'):.0f}% | {m(v, 'newer', 'auc'):.2f} | {m(v, 'older', 'auc'):.2f} |")

# Selected real pairs (real_pairs_selected.csv): chosen by reading all 175 real pairs without model scores: a clear factual error of an
# injected family, typos and weak differences left out, at most two per article, newer LLMs preferred. Scores come from the two
# per-pair files every run writes (first real pairs and second real pairs), so no run has to be repeated for this table.
SEL_F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "real_pairs_selected.csv")
if os.path.exists(SEL_F):
    import pandas as pd
    sel = pd.read_csv(SEL_F); ids = set(sel.finding_id.astype(int)); newer = set(sel[sel.group == "newer"].finding_id.astype(int)); rows_ = []
    au = lambda x: float(np.mean([(c > e) + .5 * (c == e) for c in x.cor.values for e in x.err.values])) if len(x) else float("nan")
    for arm, rr in runs.items():
        per = []
        for kind, idx, d in rr:
            if kind == "fold": continue
            a = sorted(f for f in glob.glob(f"{d}/real_scores_step*.csv") if "step0" not in f) or sorted(glob.glob(f"{d}/real_scores_step*.csv")); b = sorted(f for f in glob.glob(f"{d}/real_new_step*.csv") if "step0" not in f) or sorted(glob.glob(f"{d}/real_new_step*.csv"))
            if not a or not b: continue
            x = pd.read_csv(a[-1]).rename(columns={"fid": "finding_id"}); y = pd.read_csv(b[-1]); art = y[["finding_id", "doc_id"]]
            per.append(pd.concat([x[["finding_id", "cor", "err"]], y[["finding_id", "cor", "err"]]], ignore_index=True))
        if not per: continue
        z = per[0][["finding_id"]].copy(); z["cor"] = np.mean([p.cor.values for p in per], 0); z["err"] = np.mean([p.err.values for p in per], 0); z["finding_id"] = z.finding_id.astype(int)
        s = z[z.finding_id.isin(ids)]; rng = np.random.default_rng(0); bs = [au(s.iloc[rng.integers(0, len(s), len(s))]) for _ in range(1000)]
        rows_.append(f"| {arm} | {len(per)} | {au(z):.3f} | {au(s):.3f} [{np.percentile(bs, 2.5):.2f}, {np.percentile(bs, 97.5):.2f}] | {100 * (s.err < .5).mean():.0f}% / {100 * (s.cor < .5).mean():.0f}% | {100 * (s.err < s.cor).mean():.0f}% | {100 * (s.cor - s.err > .05).mean():.0f}% | {au(s[s.finding_id.isin(newer)]):.2f} | {au(s[~s.finding_id.isin(newer)]):.2f} | {au(z[~z.finding_id.isin(ids)]):.2f} |")
    if rows_:
        print(f"\nSelected real pairs ({len(ids)} errors, {len(newer)} from the newer LLMs, chosen by reading without model scores: clear factual error of an injected family, no typos or weak differences, at most two per article). Scores are means over the seeds of an arm; the interval is a bootstrap over pairs.\n")
        print("| Arm | Runs | AUC, all 175 errors | AUC, selected | Selected: erroneous / corrected flagged | Ranked | Ranked by 0.05 | AUC selected, newer LLMs | AUC selected, older LLMs | AUC, not selected |\n|---|---|---|---|---|---|---|---|---|---|")
        print("\n".join(rows_))
