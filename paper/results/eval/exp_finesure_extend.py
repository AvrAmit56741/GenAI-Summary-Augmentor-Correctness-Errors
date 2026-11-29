"""One-off: extend the FineSurE n=100 run to n=1000, reusing the existing 100 results (no wasted
API spend) and adding 900 new, disjoint pairs. Concurrent (ThreadPoolExecutor) since 900 sequential
calls at ~6.4s/pair would take ~96 minutes; with workers=8 this should take roughly ~12-15 minutes.

    python exp_finesure_extend.py
"""
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

import exp_finesure as fs

HERE = os.path.dirname(os.path.abspath(__file__))
OLD_RAW = os.path.join(HERE, "finesure_n100_raw.jsonl")
NEW_RAW = os.path.join(HERE, "finesure_n1000_raw.jsonl")
OUT_CSV = os.path.join(HERE, "finesure_n1000.csv")
MODEL = "openai/gpt-4o-mini"
TOTAL = 1000
WORKERS = 8
SEED = 42

lock = threading.Lock()


def main():
    key = fs.get_key()
    d = fs.load_bench()

    existing = [json.loads(l) for l in open(OLD_RAW, encoding="utf-8")]
    done_uids = {r["uid"] for r in existing}
    print(f"reusing {len(existing)} already-scored pairs from {OLD_RAW}", flush=True)

    n_new = TOTAL - len(existing)
    half = n_new // 2
    pool = d[~d.uid.isin(done_uids)]
    faithful = pool[pool.y == 1].sample(half, random_state=SEED)
    unfaithful = pool[pool.y == 0].sample(n_new - half, random_state=SEED)
    new_sample = pd.concat([faithful, unfaithful]).reset_index(drop=True)
    assert new_sample.uid.nunique() == n_new
    assert not set(new_sample.uid) & done_uids
    print(f"sampled {n_new} new disjoint pairs ({half} faithful + {n_new-half} unfaithful)", flush=True)

    # seed the new raw file with the existing 100, then append new ones as they complete
    with open(NEW_RAW, "w", encoding="utf-8") as fh:
        for r in existing:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    t0 = time.time()
    n_done = 0

    def work(row):
        res = fs.score_one(key, MODEL, row.premise, row.hypothesis)
        return {"uid": int(row.uid), "doc_id": row.doc_id, "label": row.label, "y": int(row.y), **res}

    with ThreadPoolExecutor(max_workers=WORKERS) as ex, open(NEW_RAW, "a", encoding="utf-8") as fh:
        futures = {ex.submit(work, row): row.uid for _, row in new_sample.iterrows()}
        for fut in as_completed(futures):
            row_result = fut.result()
            with lock:
                fh.write(json.dumps(row_result, ensure_ascii=False) + "\n")
                fh.flush()
                n_done += 1
                if n_done % 25 == 0 or n_done == n_new:
                    el = time.time() - t0
                    print(f"  [{n_done}/{n_new}] {el:.0f}s elapsed, {el/n_done:.1f}s/pair avg", flush=True)

    rows = [json.loads(l) for l in open(NEW_RAW, encoding="utf-8")]
    df = pd.DataFrame(rows).drop_duplicates("uid", keep="last")
    assert len(df) == TOTAL, f"expected {TOTAL} rows, got {len(df)}"
    df.to_csv(OUT_CSV, index=False)

    valid = df.dropna(subset=["faithfulness"])
    n_fail = df["faithfulness"].isna().sum()
    print(f"\n=== RESULTS (n={len(df)}, {n_fail} parse failures) ===")
    print(f"mean faithfulness | faithful(y=1): {valid[valid.y==1].faithfulness.mean():.3f}  "
          f"unfaithful(y=0): {valid[valid.y==0].faithfulness.mean():.3f}")
    from sklearn.metrics import roc_auc_score
    from scipy.stats import pointbiserialr
    auc = roc_auc_score(valid.y, valid.faithfulness)
    r, p = pointbiserialr(valid.y, valid.faithfulness)
    print(f"AUC = {auc:.3f}")
    print(f"point-biserial r = {r:.3f} (p={p:.3g}), n={len(valid)}")
    print(f"\nsaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
