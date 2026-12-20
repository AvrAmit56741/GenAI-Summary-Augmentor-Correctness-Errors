"""Per-family scores for the claim-to-claim multi-label detector (Setup 3), using the server's test.csv for the labels.

The released predictions.csv has an empty ground_truth_error_types column. This script takes the labels from the
test file the model was evaluated on, checks that its rows line up with predictions.csv, and writes per-family
precision / recall / F1 (threshold 0.5, as in analyze_hf_results.setup3).

    ~/.cache/morphevalheb_env/bin/python3 paper/results/setup3_per_family.py <path to test.csv>

Server path (script_arguments.json):
    /home/avramit/classifier/01122025/datasets/classifiers/mafat_json/parse_orgclaim_augclaim/test.csv
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(HERE, "hf", "hebrew-multilabel-correctness-error-detection-evidence-to-claim", "predictions.csv")


def norm(s):
    return " ".join(str(s).split())


def main(test_path):
    p = pd.read_csv(PRED)
    t = pd.read_csv(test_path)
    fams = [c for c in p.columns if c not in ("premise", "hypothesis", "ground_truth_error_types")]
    lab_col = next((c for c in ("error_types", "labels", "label", "ground_truth_error_types") if c in t.columns), None)
    if lab_col is None:
        sys.exit(f"no label column in test.csv; columns: {list(t.columns)}")
    print(f"predictions {len(p)} rows | test.csv {len(t)} rows | label column '{lab_col}'")

    # align: by row order if premise/hypothesis match row by row, otherwise by (premise, hypothesis) key
    same_len = len(t) == len(p)
    if same_len and (t.premise.map(norm) == p.premise.map(norm)).all() and (t.hypothesis.map(norm) == p.hypothesis.map(norm)).all():
        labels, how = t[lab_col], "row order (all premise/hypothesis pairs identical)"
    else:
        key = lambda d: d.premise.map(norm) + "\x00" + d.hypothesis.map(norm)
        tk = t.assign(_k=key(t)).drop_duplicates("_k").set_index("_k")[lab_col]
        pk = key(p)
        labels = pk.map(tk)
        miss = labels.isna() & ~pk.isin(tk.index)
        how = f"(premise, hypothesis) key; {int(miss.sum())} prediction rows not found in test.csv"
        if miss.mean() > 0.01:
            sys.exit(f"alignment failed: {how}")
    print("aligned by", how)

    gt = labels.fillna("").astype(str).str.split(",").apply(lambda xs: {x.strip() for x in xs if x.strip()})
    unknown = sorted({f for s in gt for f in s} - set(fams))
    if unknown:
        print("labels not among the model's families (ignored):", unknown)
    Y = np.array([[f in s for f in fams] for s in gt], dtype=int)
    P = (p[fams].values >= 0.5).astype(int)
    pr, rc, f1, sup = precision_recall_fscore_support(Y, P, average=None, zero_division=0)
    per = pd.DataFrame({"family": fams, "support": sup, "precision": pr, "recall": rc, "f1": f1}).sort_values("f1", ascending=False)
    micro = precision_recall_fscore_support(Y, P, average="micro", zero_division=0)[:3]
    macro = precision_recall_fscore_support(Y, P, average="macro", zero_division=0)[:3]
    clean = Y.sum(1) == 0
    out = {"n_claims": int(len(p)), "n_clean_claims": int(clean.sum()), "alignment": how,
           "micro_p_r_f1": [round(float(x), 4) for x in micro], "macro_p_r_f1": [round(float(x), 4) for x in macro],
           "false_alarm_rate_on_clean_claims": round(float((P[clean].sum(1) > 0).mean()), 4) if clean.any() else None,
           "per_family": per.round(4).to_dict("records")}
    per.round(4).to_csv(os.path.join(HERE, "setup3_per_family.csv"), index=False)
    with open(os.path.join(HERE, "setup3_per_family.json"), "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_family"}, indent=1))
    print(per.round(3).to_string(index=False))
    print("\ncheck: the paper reports micro P/R/F1 0.674 / 0.945 / 0.787 on 41,650 pairs")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
