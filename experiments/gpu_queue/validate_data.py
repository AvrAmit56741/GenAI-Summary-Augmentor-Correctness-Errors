"""Checks of datasets 6 and 7 before the server runs. Prints PASS / FAIL / INFO lines and writes validate_data_report.txt.
    python validate_data.py        (needs pandas, scikit-learn; the tokenizer check needs transformers and the released verifier)
"""
import difflib, os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", ".."); FD = os.path.join(REPO, "thesisdatasets", "finetune_datasets")
D = os.path.join(FD, "6_verifier_retrain_balanced_errors"); EV = os.path.join(REPO, "paper", "results", "eval"); sys.path.insert(0, EV)
out = []; fails = 0
def say(kind, msg):
    global fails
    fails += kind == "FAIL"; line = f"{kind:4} {msg}"; out.append(line); print(line, flush=True)
def check(ok, msg, detail=""): say("PASS" if ok else "FAIL", msg + (f" [{detail}]" if detail else ""))
L = {n: pd.read_csv(os.path.join(D, n + ".csv")) for n in ["train_A1_generic", "train_A2_morph", "train_A3_both", "train_B1", "train_B2", "validation_pairs", "eval_balanced_heldout"]}
KS = ["k1", "k2", "k3", "k4"]; TRAIN = [n for n in L if n.startswith("train")]
GENERIC = {"entity_person_swap", "number_swap", "sentence_negation", "entity_location_swap", "entity_organization_swap", "entity_date_swap", "entity_event_swap", "entity_title_swap", "measure_unit_swap"}
fam = lambda s: [x.strip() for x in str(s).split(",") if x.strip() and x.strip() != "nan"]
wdiff = lambda a, b: sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, str(a).split(), str(b).split(), autojunk=False).get_opcodes() if t != "equal")
# ---------------------------------------------------------------- 1. basic integrity
for n, d in L.items():
    check(d[["premise", "hypothesis", "label"]].notna().all().all(), f"{n}: no empty premise, hypothesis or label")
    check(set(d.label) <= {"entailment", "contradiction"}, f"{n}: labels are entailment / contradiction only")
    check((d[d.neg_type == "faithful"].label == "entailment").all() and (d[d.neg_type.isin(KS + ["dense", "wrong_article"])].label == "contradiction").all(), f"{n}: label agrees with the construction (faithful = entailment; k1-k4, dense, wrong article = contradiction)")
    g = d.groupby(["premise", "hypothesis"]).label.nunique(); check((g == 1).all(), f"{n}: no pair appears with two different labels", f"{int((g > 1).sum())} conflicting")
    dup = int(d.duplicated(["premise", "hypothesis"]).sum()); say("INFO", f"{n}: {dup} duplicate (article, summary) rows of {len(d)}")
# ---------------------------------------------------------------- 2. sparse negatives
for n, d in L.items():
    k = d[d.neg_type.isin(KS)]
    check(k.original_hypothesis.notna().all(), f"{n}: every k1-k4 row names its faithful original")
    pos = set(zip(d[d.label == "entailment"].doc_id, d[d.label == "entailment"].hypothesis))
    has = np.array([(a, b) in pos for a, b in zip(k.doc_id, k.original_hypothesis)]); check(has.all(), f"{n}: every k1-k4 row has its original as a faithful row of the same file on the same article", f"{int((~has).sum())} without")
    check((k.hypothesis != k.original_hypothesis).all(), f"{n}: every k1-k4 copy differs from its original")
    check((k.n_errors == k.neg_type.str[1:].astype(int)).all(), f"{n}: n_errors equals the level in neg_type")
    nf = k.error_types.apply(lambda s: len(fam(s))); say("INFO", f"{n}: families named per row, by level: " + str({kk: round(float(nf[k.neg_type == kk].mean()), 2) for kk in KS}))
    wd = np.array([wdiff(a, b) for a, b in zip(k.original_hypothesis, k.hypothesis)])
    med = {kk: int(np.median(wd[(k.neg_type == kk).values])) for kk in KS}; say("INFO", f"{n}: median changed words per level {med}; max {int(wd.max())}; rows with more than 30 changed words {int((wd > 30).sum())}")
    check(med["k1"] <= med["k2"] <= med["k3"] <= med["k4"], f"{n}: changed words grow with the number of errors")
    check((wd > 0).all(), f"{n}: every copy changes at least one word")
    lr = (k.hypothesis.str.split().str.len() / k.original_hypothesis.str.split().str.len()); say("INFO", f"{n}: length of copy / original: median {lr.median():.3f}, 1st pct {lr.quantile(.01):.2f}, 99th pct {lr.quantile(.99):.2f}")
# ---------------------------------------------------------------- 3. the three ablation arms differ only in the kind of error
A1, A2, A3 = L["train_A1_generic"], L["train_A2_morph"], L["train_A3_both"]
key = lambda d, t: set(zip(d[d.neg_type == t].premise, d[d.neg_type == t].hypothesis))
for t in ["natural", "faithful"]:
    check(key(A1, t) == key(A2, t) == key(A3, t), f"ablation: the {t} rows are identical in the three arms")
f1 = set(sum(A1[A1.neg_type.isin(KS)].error_types.apply(fam).tolist(), [])); f2 = set(sum(A2[A2.neg_type.isin(KS)].error_types.apply(fam).tolist(), []))
check(f1 <= GENERIC, "ablation A1: only generic families", str(sorted(f1 - GENERIC))); check(not (f2 & GENERIC), "ablation A2: no generic family", str(sorted(f2 & GENERIC)))
for nm, d in [("A1", A1), ("A2", A2), ("A3", A3)]:
    k = d[d.neg_type.isin(KS)]; wd = np.array([wdiff(a, b) for a, b in zip(k.original_hypothesis, k.hypothesis)])
    say("INFO", f"ablation {nm}: sparse negatives {len(k)}, articles {k.doc_id.nunique()}, sources {k.source.value_counts().to_dict()}, median summary words {int(k.hypothesis.str.split().str.len().median())}, mean changed words {wd.mean():.2f}")
# ---------------------------------------------------------------- 4. leakage between files
def arts(d): return set(d[d.neg_type != "natural"].premise.astype(str)) if "neg_type" in d else set(d.premise.astype(str))
H, V = L["eval_balanced_heldout"], L["validation_pairs"]
for n in TRAIN:
    check(not (arts(L[n]) & arts(H)), f"{n}: no Hebrew article shared with the held-out file", str(len(arts(L[n]) & arts(H))))
    check(not (arts(L[n]) & arts(V)), f"{n}: no Hebrew article shared with the validation pairs", str(len(arts(L[n]) & arts(V))))
    nat = L[n][L[n].neg_type == "natural"]; vn = V[V.neg_type == "natural"]
    check(not (set(zip(nat.premise, nat.hypothesis)) & set(zip(vn.premise, vn.hypothesis))), f"{n}: no Natural pair shared with the validation pairs")
check(not (arts(V) & arts(H)), "validation pairs and held-out file share no article", str(len(arts(V) & arts(H))))
try:
    import run_eval as R
    b = R.load_bench(); bi = set(b[b.part == "MAFAT-Aug"].premise.astype(str)); bn = set(zip(b[b.part != "MAFAT-Aug"].premise.astype(str), b[b.part != "MAFAT-Aug"].hypothesis.astype(str))); bna = set(b[b.part != "MAFAT-Aug"].premise.astype(str))
    for n in TRAIN + ["validation_pairs"]:
        d = L[n]; ov = arts(d) & bi; check(not ov, f"{n}: no Hebrew article of the benchmark's Injected part", str(len(ov)))
        nat = d[d.neg_type == "natural"]; check(not (set(zip(nat.premise.astype(str), nat.hypothesis.astype(str))) & bn), f"{n}: no Natural pair of the benchmark")
        say("INFO", f"{n}: Natural rows whose article is also a benchmark Natural article: {int(nat.premise.astype(str).isin(bna).sum())} of {len(nat)}")
    say("INFO", f"held-out file: articles also in the benchmark's Injected part: {len(arts(H) & bi)} of {len(arts(H))}")
    real = pd.read_csv(os.path.join(EV, "real_error_summaries.csv")); ra = set(real.premise.astype(str))
    for n in L: check(not (set(L[n].premise.astype(str)) & ra), f"{n}: no article of the 333 real erroneous summaries", str(len(set(L[n].premise.astype(str)) & ra)))
except Exception as e: say("INFO", f"benchmark / real-error checks skipped: {e}")
te = pd.read_csv(os.path.join(FD, "1_binary_verifier_RELEASED_041225", "test.csv")); tp = set(zip(te.premise.astype(str), te.hypothesis.astype(str))); ta = set(te.premise.astype(str))
for n in TRAIN:
    d = L[n]; check(not (set(zip(d.premise.astype(str), d.hypothesis.astype(str))) & tp), f"{n}: no pair of the released test split")
    say("INFO", f"{n}: Hebrew articles also in the released test split: {len(arts(d) & ta)}")
for old in ["train_R1", "train_R2", "train_R3"]:
    f = os.path.join(FD, "4_verifier_retrain_sparse_errors", old + ".csv")
    if os.path.exists(f):
        o = pd.read_csv(f, usecols=["premise"]); ov = arts(H) & set(o.premise.astype(str)); say("INFO", f"experiment 1: held-out articles that are in {old} (first-design training): {len(ov)} of {len(arts(H))}")
ro = pd.read_csv(os.path.join(FD, "1_binary_verifier_RELEASED_041225", "train.csv"), usecols=["premise"]); say("INFO", f"held-out articles that are in the released verifier's training file: {len(arts(H) & set(ro.premise.astype(str)))} of {len(arts(H))}")
# ---------------------------------------------------------------- 5. wrong-article and dense rows
B2 = L["train_B2"]; w = B2[B2.neg_type == "wrong_article"]
check((w.summary_doc_id != w.doc_id).all(), "B2 wrong-article rows: the summary comes from another article")
fa = B2[B2.neg_type == "faithful"]; fs = set(fa.hypothesis); check((~w.hypothesis.isin(fs)).mean() < 0.01, "B2 wrong-article rows: the summary is a faithful summary of the file (under 1% differ, by text normalization)", str(int((~w.hypothesis.isin(fs)).sum())))
right = dict(zip(zip(fa.doc_id, fa.hypothesis), fa.premise)); same = sum(1 for d_, h_, p_ in zip(w.summary_doc_id, w.hypothesis, w.premise) if right.get((d_, h_)) == p_); check(same == 0, "B2 wrong-article rows: the article is not the summary's own article", str(same))
dn = L["train_B1"][L["train_B1"].neg_type == "dense"]; say("INFO", f"B1 dense rows: families per row median {int(dn.error_types.apply(lambda s: len(fam(s))).median())}")
# ---------------------------------------------------------------- 6. can the files be solved without the article?
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from sklearn.metrics import roc_auc_score
def ngram(train, test, name):
    m = make_pipeline(make_union(TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)), LogisticRegression(C=10, max_iter=2000))
    m.fit(train.hypothesis.astype(str), (train.label == "entailment").astype(int)); p = m.predict_proba(test.hypothesis.astype(str))[:, 1]; y = (test.label == "entailment").astype(int).values
    res = {"all": round(roc_auc_score(y, p), 3)}
    for kk in KS + ["dense"]:
        s = (test.neg_type == kk).values | (y == 1)
        if (test.neg_type == kk).any(): res[kk] = round(roc_auc_score(y[s], p[s]), 3)
    say("INFO", f"summary-only n-gram classifier, {name}: AUC {res}")
    return res
heb = lambda d: d[d.neg_type != "natural"]
r = ngram(heb(L["train_B1"]), H, "trained on B1 (Hebrew part), tested on the held-out file")
check(r.get("k1", 0) < 0.75, "held-out one-error pairs are not solvable from the summary alone (n-gram AUC below 0.75)", str(r.get("k1")))
ngram(heb(L["train_B1"]), heb(V), "trained on B1 (Hebrew part), tested on the validation pairs")
for nm in ["train_A1_generic", "train_A2_morph"]: ngram(heb(L[nm]), H, f"trained on {nm} (Hebrew part), tested on the held-out file")
# ---------------------------------------------------------------- 7. held-out file composition
hk = H[H.neg_type.isin(KS)]; hg = hk.error_types.apply(lambda s: all(x in GENERIC for x in fam(s))); hm = hk.error_types.apply(lambda s: not any(x in GENERIC for x in fam(s)))
say("INFO", f"held-out file: {H.doc_id.nunique()} articles; one-error rows per family {hk[hk.neg_type == 'k1'].error_types.value_counts().to_dict()}")
say("INFO", f"held-out file: negatives with only generic families {int(hg.sum())}, only Hebrew-specific {int(hm.sum())}, mixed {int((~hg & ~hm).sum())}; by level generic/specific " + str({kk: (int((hg & (hk.neg_type == kk)).sum()), int((hm & (hk.neg_type == kk)).sum())) for kk in KS}))
check(H[H.neg_type == "faithful"].doc_id.nunique() >= 50, "held-out file: at least 50 articles with a faithful summary", str(H[H.neg_type == "faithful"].doc_id.nunique()))
# ---------------------------------------------------------------- 8. token lengths
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric"), trust_remote_code=True)
    for n in ["train_B2", "eval_balanced_heldout", "validation_pairs"]:
        d = heb(L[n]).drop_duplicates(["premise", "hypothesis"]); ua = {a: len(x) for a, x in zip(d.premise.unique(), tok(list(map(str, d.premise.unique())), add_special_tokens=False)["input_ids"])}
        s = np.array([len(x) for x in tok(list(map(str, d.hypothesis)), add_special_tokens=False)["input_ids"]]); t = d.premise.map(ua).values + s + 3
        say("INFO", f"{n}: tokens per pair median {int(np.median(t))}, max {int(t.max())}; over 4,096: {int((t > 4096).sum())}; over 3,072: {int((t > 3072).sum())} of {len(t)}")
except Exception as e: say("INFO", f"token-length check skipped: {e}")
# ---------------------------------------------------------------- 9. dataset 7 (experiments 7 and 8)
D7 = os.path.join(FD, "7_verifier_released_recipe_clean"); nrm = lambda x: " ".join(str(x).split())
if not os.path.exists(os.path.join(D7, "train_CJ.csv")): say("INFO", "dataset 7 not built (needed only for experiments 7 and 8): python " + os.path.join("thesisdatasets", "finetune_datasets", "7_verifier_released_recipe_clean", "build_clean_released_dataset.py"))
else:
    C = {n: pd.read_csv(os.path.join(D7, n + ".csv")) for n in ["train_CJ", "train_CI", "train_CN", "validation_CJ", "validation_CI", "validation_CN"]}
    A7 = {n: set(d.premise.map(nrm)) for n, d in C.items()}; R1 = os.path.join(FD, "1_binary_verifier_RELEASED_041225")
    rel = pd.read_csv(os.path.join(R1, "train.csv")); tst = set(pd.read_csv(os.path.join(R1, "test.csv")).premise.map(nrm))
    cwd = os.getcwd(); os.chdir(EV)
    from run_eval import load_bench
    bn = load_bench(); os.chdir(cwd)
    ev_sets = {"the 333 real erroneous summaries": set(pd.read_csv(os.path.join(EV, "real_error_summaries.csv")).premise.map(nrm)), "the benchmark": set(bn.premise.map(nrm)),
               "the released test split": tst, "the held-out pairs of dataset 6": set(L["eval_balanced_heldout"].premise.map(nrm))}
    for n in C:
        d = C[n]; check(d[["premise", "hypothesis", "label"]].notna().all().all() and set(d.label) == {"entailment", "contradiction"}, f"{n}: no empty field, both labels present", str(d.label.value_counts().to_dict()))
        for en, es in ev_sets.items(): check(not (A7[n] & es), f"{n}: no article of {en}", f"{len(A7[n] & es)} shared")
        g = d.groupby(["premise", "hypothesis"]).label.nunique(); check((g == 1).all(), f"{n}: no pair appears with two different labels", f"{int((g > 1).sum())} conflicting")
    for n in ["train_CJ", "train_CI", "train_CN"]: check(not (A7[n] & set(L["validation_pairs"].premise.map(nrm))), f"{n}: no article of dataset 6's validation pairs")
    for a_, b_ in [("train_CJ", "validation_CJ"), ("train_CI", "validation_CI"), ("train_CN", "validation_CN"), ("train_CJ", "validation_CI"), ("train_CJ", "validation_CN")]: check(not (A7[a_] & A7[b_]), f"{a_} and {b_} share no article")
    check(C["train_CI"].source.notna().all() and C["train_CN"].source.isna().all(), "train_CI has only Hebrew-article rows and train_CN only translated rows")
    check(len(C["train_CI"]) + len(C["train_CN"]) == len(C["train_CJ"]) and not (A7["train_CI"] & A7["train_CN"]), "train_CI and train_CN split train_CJ exactly, with no shared article", f"{len(C['train_CI'])} + {len(C['train_CN'])} = {len(C['train_CJ'])}")
    k7 = lambda d: set(zip(d.premise, d.hypothesis, d.label)); check(k7(C["train_CJ"]) <= k7(rel), "every row of train_CJ is a row of the released training file")
    lost = rel[~rel.premise.map(nrm).isin(A7["train_CJ"])]; check(lost.premise.map(nrm).isin(set().union(*ev_sets.values())).all(), "every removed row is on an article of an evaluation set", f"{len(lost)} rows removed")
    for n in ["train_CJ", "train_CI", "train_CN"]:
        d = C[n]; sh = (d.label == "entailment").mean(); say("INFO", f"{n}: {len(d)} rows, faithful share {sh:.3f}, steps per epoch at batch 16: {len(d) // 16}, epochs in 1,140 steps: {1140 * 16 / len(d):.2f}")
    relh = rel[rel.source.notna()]; say("INFO", f"Hebrew-article rows, faithful share: released {((relh.label == 'entailment').mean()):.3f}, train_CI {((C['train_CI'].label == 'entailment').mean()):.3f}; sources released {relh.source.value_counts().to_dict()}, train_CI {C['train_CI'].source.value_counts().to_dict()}")
    for n in ["validation_CI", "validation_CN"]: check(C[n].label.value_counts().min() >= 100, f"{n}: at least 100 rows of each label for checkpoint selection", str(C[n].label.value_counts().to_dict()))
    # the faithful-replay rows of experiments 4 and 6
    b2 = L["train_B2"]; kk = b2[b2.neg_type.isin(KS)]; kk = pd.concat([g.sample(min(len(g), 1000), random_state=0) for _, g in kk.groupby("neg_type")])
    used = set(zip(kk.premise, kk.original_hypothesis)); f2 = b2[b2.neg_type == "faithful"]; free = f2[[(a_, h_) not in used for a_, h_ in zip(f2.premise, f2.hypothesis)]]
    check(len(free) >= 2000 and (free.label == "entailment").all(), "faithful replay: at least 2,000 faithful rows that are not the original of a training pair", f"{len(free)}: {free.method.fillna('reference').value_counts().to_dict()}")
    check(not (set(free.premise.map(nrm)) & set(L["eval_balanced_heldout"].premise.map(nrm))), "faithful replay rows share no article with the held-out pairs")
# ---------------------------------------------------------------- 10. dataset 8 (experiment 9)
D8 = os.path.join(FD, "8_real_error_pairs")
if not os.path.exists(os.path.join(D8, "real_pairs.csv")): say("INFO", "dataset 8 not built (needed only for experiment 9): python " + os.path.join("thesisdatasets", "finetune_datasets", "8_real_error_pairs", "build_real_error_pairs.py"))
else:
    nrm = lambda x: " ".join(str(x).split()); rp = pd.read_csv(os.path.join(D8, "real_pairs.csv")); rf = pd.read_csv(os.path.join(D8, "real_folds.csv")); rl = pd.read_csv(os.path.join(EV, "real_error_summaries.csv"))
    check(len(rp) == 88 and rp[["premise", "hypothesis", "original_hypothesis"]].notna().all().all() and (rp.hypothesis != rp.original_hypothesis).all(), "real pairs: 88 pairs, none empty, error and correction differ")
    check(set(rp.hypothesis) <= set(rl.summary.map(nrm)), "real pairs: every erroneous summary is one of the 333 real erroneous summaries")
    check(rp.groupby("premise").fold.nunique().max() == 1 and rp.groupby("doc_id").fold.nunique().max() == 1, "real pairs: all pairs of an article are in one fold")
    check(set(rl.doc_id.astype(str)) == set(rf.doc_id.astype(str)) and not rf.doc_id.duplicated().any(), "real folds: every article of the 333 summaries has exactly one fold", str(len(rf)))
    check(dict(zip(rp.doc_id.astype(str), rp.fold)).items() <= dict(zip(rf.doc_id.astype(str), rf.fold)).items(), "real pairs and real folds agree on the fold of every article")
    m = rl.assign(doc_id=rl.doc_id.astype(str)).merge(rf.assign(doc_id=rf.doc_id.astype(str)), on="doc_id"); check(m.groupby(m.premise.map(nrm)).fold.nunique().max() == 1, "real folds: no article text is in two folds")
    check(rp.fold.value_counts().min() >= 12 and m.fold.value_counts().min() >= 50, "real folds: at least 12 pairs and 50 erroneous summaries in every fold", f"pairs {rp.fold.value_counts().sort_index().to_dict()}, summaries {m.fold.value_counts().sort_index().to_dict()}")
    check(not (set(rp.premise) & set(L["train_B2"].premise.map(nrm))) and not (set(rl.premise.map(nrm)) & set(L["train_B2"].premise.map(nrm))), "no article of the real pairs or of the 333 summaries is in train_B2 (the injected pairs and replay rows of experiment 9)")
    wd8 = np.array([wdiff(a_, b_) for a_, b_ in zip(rp.original_hypothesis, rp.hypothesis)]); check((wd8 > 0).all() and np.median(wd8) <= 5, "real pairs: every correction changes at least one word, median at most 5", f"median {int(np.median(wd8))}, max {int(wd8.max())}")
    lr8 = rp.hypothesis.str.split().str.len() / rp.original_hypothesis.str.split().str.len(); say("INFO", f"real pairs: length error / correction median {lr8.median():.3f}, min {lr8.min():.3f}, max {lr8.max():.3f}; clean_original {int(rp.clean_original.sum())}; per model {rp.model.value_counts().to_dict()}")
    say("INFO", f"real pairs: the corrected summary of {int(rp.original_hypothesis.isin(set(rp.hypothesis)).sum())} pairs is the erroneous summary of another pair; summaries with more than one pair {int((rp.hypothesis.value_counts() > 1).sum())}")
# ---- dataset 9: sentence pairs (experiment 10)
D9 = os.path.join(FD, "9_sentence_pairs")
if not os.path.exists(os.path.join(D9, "sent_train.csv")): say("INFO", "dataset 9 not built (needed only for experiment 10): python " + os.path.join("thesisdatasets", "finetune_datasets", "9_sentence_pairs", "build_sentence_pairs.py"))
else:
    s9 = pd.read_csv(os.path.join(D9, "sent_train.csv")); v9 = pd.read_csv(os.path.join(D9, "sent_validation.csv")); r9 = pd.read_csv(os.path.join(D9, "sent_real_pairs.csv"))
    check(len(s9) >= 9000 and set(s9.neg_type) == {"k1", "k2", "k3", "k4"} and set(s9.label) == {"contradiction"}, "sentence pairs: at least 9,000 injected training pairs, all labelled unfaithful", f"{len(s9)}")
    check(not (s9.hypothesis == s9.original_hypothesis).any() and not (r9.hypothesis == r9.original_hypothesis).any(), "sentence pairs: no pair with two identical sentences")
    check(set(s9.premise) <= set(L["train_B2"].premise) and not (set(s9.premise) & set(v9.premise)), "sentence pairs: training articles are training articles of dataset 6; none is a validation article")
    check(s9.hypothesis.str.split().str.len().median() <= 40 and (s9.hypothesis.str.split().str.len() < 150).mean() > 0.99, "sentence pairs: the texts are single sentences (median at most 40 words)", f"median {s9.hypothesis.str.split().str.len().median():.0f} words")
    if os.path.exists(os.path.join(D8, "real_pairs.csv")):
        rp9 = pd.read_csv(os.path.join(D8, "real_pairs.csv")); f8 = dict(zip(rp9.finding_id, rp9.fold))
        check(set(r9.finding_id) == set(rp9.finding_id) and all(f8[a_] == b_ for a_, b_ in zip(r9.finding_id, r9.fold)), "real sentence pairs: every real pair is present, with the fold of dataset 8", f"{len(r9)} sentence pairs from {r9.finding_id.nunique()} pairs")
        check(not (set(r9.premise) & set(L["train_B2"].premise)), "real sentence pairs: no article is in the injected training file")
say("INFO", f"total FAIL lines: {fails}"); open(os.path.join(HERE, "validate_data_report.txt"), "w").write("\n".join(out) + "\n")
