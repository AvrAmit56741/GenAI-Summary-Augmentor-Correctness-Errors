"""Robustness of the claim-to-claim (Setup 3) scores: duplicates and documents shared with other splits.
The released predictions.csv (41,650 rows) was made on pairs built from the claim-level mafat_test.csv (20,825 corrupted
claims + the same number of identity pairs). That file repeats many pairs and contains the validation documents.
    ~/.cache/morphevalheb_env/bin/python3 setup3_per_family_checks.py "<training-data folder>"  -> setup3_per_family_checks.txt
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.metrics import precision_recall_fscore_support as prf
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(sys.argv[1], "4_multilabel_setup2_claim_level")
norm = lambda s: " ".join(str(s).split())
p = pd.read_csv(os.path.join(HERE, "hf/hebrew-multilabel-correctness-error-detection-evidence-to-claim/predictions.csv"))
fams = [c for c in p.columns if c not in ("premise", "hypothesis", "ground_truth_error_types")]
m = pd.read_csv(os.path.join(D, "mafat_test.csv"), usecols=["hypothesis", "error_types", "doc_id", "original_claim"])
v = set(pd.read_csv(os.path.join(D, "mafat_validation.csv"), usecols=["doc_id"]).doc_id); tr = set(pd.read_csv(os.path.join(D, "mafat_train.csv"), usecols=["doc_id"]).doc_id)
m["k"] = m.original_claim.map(norm) + "\x00" + m.hypothesis.map(norm); m["ki"] = m.original_claim.map(norm) + "\x00" + m.original_claim.map(norm)
lab = pd.concat([m[["k", "error_types", "doc_id"]], m[["ki", "doc_id"]].rename(columns={"ki": "k"}).assign(error_types="")]).drop_duplicates("k").set_index("k")
p["k"] = p.premise.map(norm) + "\x00" + p.hypothesis.map(norm); p = p[p.k.isin(lab.index)].copy()
p["types"] = p.k.map(lab.error_types).fillna(""); p["doc"] = p.k.map(lab.doc_id)
out = []
def rep(name, d):
    Y = np.array([[f in {x.strip() for x in t.split(",")} for f in fams] for t in d.types], dtype=int); P = (d[fams].values >= 0.5).astype(int)
    mi = prf(Y, P, average="micro", zero_division=0)[:3]; ma = prf(Y, P, average="macro", zero_division=0)[:3]; clean = Y.sum(1) == 0
    out.append(f"{name:58s} n={len(d):6d} docs={d.doc.nunique():4d} micro P/R/F1 {mi[0]:.3f}/{mi[1]:.3f}/{mi[2]:.3f}  macro F1 {ma[2]:.3f}  false alarms on unchanged claims {(P[clean].sum(1) > 0).mean():.4f}")
rep("all prediction rows (as reported)", p)
u = p.drop_duplicates("k"); rep("unique pairs", u)
rep("unique pairs, documents not in validation or training", u[~u.doc.isin(v | tr)])
rep("unique pairs, validation documents only", u[u.doc.isin(v)])
out.append(f"test documents {m.doc_id.nunique()} | also in validation {len(set(m.doc_id) & v)} | also in training {len(set(m.doc_id) & tr)}")
open(os.path.join(HERE, "setup3_per_family_checks.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
