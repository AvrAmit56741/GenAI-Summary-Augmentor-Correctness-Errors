"""Reproduce the FineSurE report from the cached raw scores -- no API calls, no randomness.
Source of truth for the numbers quoted in the dashboard and docs/experiments.md.

Reports on the full accumulated cache (`finesure_n1000_raw.jsonl` -- the name is historical,
it now holds every pair ever scored across every round: the original label-balanced n=100, the
label-balanced extension to n=1,000, the part-rebalancing pass, and subsequent batches). Just
append more scored rows to that file and rerun this script to get an updated report.

    python exp_finesure_report.py
"""
import json
import os

import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.metrics import roc_auc_score

import exp_finesure as fs

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "finesure_n1000_raw.jsonl")
OUT = os.path.join(HERE, "finesure_all.csv")


def main():
    d = fs.load_bench()
    d["part"] = d.source.notna().map({True: "MAFAT-Aug", False: "mFACT-He"})

    rows = [json.loads(l) for l in open(CACHE, encoding="utf-8")]
    df = pd.DataFrame(rows).drop_duplicates("uid", keep="last")
    df = df.merge(d[["uid", "part"]], on="uid", how="left")
    df.to_csv(OUT, index=False)

    valid = df.dropna(subset=["faithfulness"])
    print(f"n={len(df)}, parse failures={df.faithfulness.isna().sum()}")
    auc = roc_auc_score(valid.y, valid.faithfulness)
    r, p = pointbiserialr(valid.y, valid.faithfulness)
    print(f"Overall: AUC={auc:.3f}  r={r:.3f} (p={p:.3g})  n={len(valid)}")
    print(f"  mean faithfulness | faithful(y=1)={valid[valid.y==1].faithfulness.mean():.3f}"
          f"  unfaithful(y=0)={valid[valid.y==0].faithfulness.mean():.3f}")
    for part in ["MAFAT-Aug", "mFACT-He"]:
        sub = valid[valid.part == part]
        auc_p = roc_auc_score(sub.y, sub.faithfulness)
        print(f"  [{part}] AUC={auc_p:.3f}  n={len(sub)}  "
              f"faithful_mean={sub[sub.y==1].faithfulness.mean():.3f}  "
              f"unfaithful_mean={sub[sub.y==0].faithfulness.mean():.3f}")
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
