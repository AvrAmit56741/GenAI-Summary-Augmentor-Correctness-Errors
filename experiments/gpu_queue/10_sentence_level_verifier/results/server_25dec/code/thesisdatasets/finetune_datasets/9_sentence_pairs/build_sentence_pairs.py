"""Dataset 9: sentence-level pairs for experiment 10 (sentence-level verifier).

Every pair of datasets 6 and 8 (a faithful summary and its copy with errors; a real erroneous summary and its
correction) is cut down to the sentences that differ: (article, faithful sentence, erroneous sentence).

    python build_sentence_pairs.py
Reads   ../6_verifier_retrain_balanced_errors/train_B2.csv, validation_pairs.csv   ../8_real_error_pairs/real_pairs.csv
Writes  sent_train.csv        injected sentence pairs of the training articles (columns as dataset 6, so the pairwise script reads it)
        sent_validation.csv   injected sentence pairs of the validation articles, plus that file's faithful and Natural rows unchanged
        sent_real_pairs.csv   real sentence pairs with the fold of dataset 8
        build_report.txt
"""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "gpu_queue", "common"))
from sentences import changed_pairs
D6 = os.path.join(HERE, "..", "6_verifier_retrain_balanced_errors"); D8 = os.path.join(HERE, "..", "8_real_error_pairs"); KS = ["k1", "k2", "k3", "k4"]; rep = []
def cut(d):
    rows = []; lost = 0
    for r in d[d.neg_type.isin(KS) & d.original_hypothesis.notna()].itertuples():
        cp = changed_pairs(r.original_hypothesis, r.hypothesis); lost += not cp
        rows += [dict(premise=r.premise, hypothesis=c, original_hypothesis=o, label="contradiction", neg_type=r.neg_type, error_types=r.error_types, doc_id=r.doc_id) for o, c in cp]
    return pd.DataFrame(rows), lost
t = pd.read_csv(os.path.join(D6, "train_B2.csv")); st, lost = cut(t); st.to_csv(os.path.join(HERE, "sent_train.csv"), index=False)
rep.append(f"sent_train.csv: {len(st)} sentence pairs from {int((t.neg_type.isin(KS) & t.original_hypothesis.notna()).sum())} summary pairs ({lost} without an aligned changed sentence); per number of errors in the summary {st.neg_type.value_counts().sort_index().to_dict()}")
v = pd.read_csv(os.path.join(D6, "validation_pairs.csv")); sv, lost = cut(v)
sv = pd.concat([sv, v[v.neg_type.isin(["faithful", "natural"])][["premise", "hypothesis", "original_hypothesis", "label", "neg_type", "error_types", "doc_id"]]], ignore_index=True); sv.to_csv(os.path.join(HERE, "sent_validation.csv"), index=False)
rep.append(f"sent_validation.csv: {int(sv.neg_type.isin(KS).sum())} sentence pairs ({lost} summary pairs without one), {int((sv.neg_type == 'faithful').sum())} faithful and {int((sv.neg_type == 'natural').sum())} Natural rows unchanged")
assert not (set(st.premise) & set(sv.premise)), "a validation article is a training article"
p = pd.read_csv(os.path.join(D8, "real_pairs.csv")); rows = []
for r in p.itertuples():
    for o, c in changed_pairs(r.original_hypothesis, r.hypothesis):
        rows.append(dict(finding_id=r.finding_id, doc_id=r.doc_id, model=r.model, family=r.family, edit=r.edit, premise=r.premise, hypothesis=c, original_hypothesis=o, clean_original=True, fold=r.fold))
sr = pd.DataFrame(rows); sr.to_csv(os.path.join(HERE, "sent_real_pairs.csv"), index=False)
assert set(sr.finding_id) == set(p.finding_id) and not (set(sr.premise) & set(t.premise))
rep.append(f"sent_real_pairs.csv: {len(sr)} sentence pairs from {p.finding_id.nunique()} real pairs; per fold {sr.fold.value_counts().sort_index().to_dict()}")
rep.append(f"words per sentence, median: injected faithful {st.original_hypothesis.str.split().str.len().median():.0f}, injected erroneous {st.hypothesis.str.split().str.len().median():.0f}, real corrected {sr.original_hypothesis.str.split().str.len().median():.0f}, real erroneous {sr.hypothesis.str.split().str.len().median():.0f}")
rep.append(f"identical sentence pairs: injected {int((st.hypothesis == st.original_hypothesis).sum())}, real {int((sr.hypothesis == sr.original_hypothesis).sum())}")
open(os.path.join(HERE, "build_report.txt"), "w").write("\n".join(rep) + "\n"); print("\n".join(rep))
