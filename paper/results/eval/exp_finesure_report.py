"""Reproduce the final FineSurE n=1000 report (450 Injected + 450 Natural + the original 100)
from the cached raw scores -- no API calls, no randomness. Source of truth for the numbers
quoted in the dashboard and docs/experiments.md.

    python exp_finesure_report.py
"""
import json
import os

import pandas as pd
from scipy.stats import pointbiserialr
from sklearn.metrics import roc_auc_score

import exp_finesure as fs

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = fs.load_bench()
    d["part"] = d.source.notna().map({True: "MAFAT-Aug", False: "mFACT-He"})

    rows = [json.loads(l) for l in open(os.path.join(HERE, "finesure_n1000_raw.jsonl"), encoding="utf-8")]
    rows_by_uid = {r["uid"]: r for r in rows}

    orig100 = [json.loads(l) for l in open(os.path.join(HERE, "finesure_n100_raw.jsonl"), encoding="utf-8")]
    orig_uids = set(r["uid"] for r in orig100)

    cached_uids = set(rows_by_uid.keys()) - orig_uids
    by_part = d[d.uid.isin(cached_uids)].groupby("part").uid.apply(sorted).to_dict()
    keep_mafat = set(by_part["MAFAT-Aug"])
    keep_mfact = set(sorted(by_part["mFACT-He"])[:450])
    assert len(keep_mafat) == 450 and len(keep_mfact) == 450, "cache doesn't have the expected 450/450 split"

    final_uids = orig_uids | keep_mafat | keep_mfact
    assert len(final_uids) == 1000

    df = pd.DataFrame([rows_by_uid[u] for u in final_uids]).drop_duplicates("uid", keep="last")
    df = df.merge(d[["uid", "part"]], on="uid", how="left")
    out_csv = os.path.join(HERE, "finesure_n1000_partstrat.csv")
    df.to_csv(out_csv, index=False)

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
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    main()
