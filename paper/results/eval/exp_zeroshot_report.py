"""Report for the zero-shot judge (GPT-5.4-mini, prompt v2) from the cached raw scores -- no API calls.
Uses analyze.evaluate (same protocol as every other baseline: tau_b, AUC with article-grouped
bootstrap CIs, out-of-fold BAcc, paired bootstrap vs MorphEvalHeb). Pairs from the prompt-tuning
dev articles are excluded; MorphEvalHeb and FineSurE are evaluated on the same pairs.

    python exp_zeroshot_report.py [v2]   -> zeroshot_{variant}_meta_eval.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

import analyze

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "Zero-shot judge (GPT-5.4-mini)"


def main(variant="v2"):
    raw = [json.loads(l) for l in open(os.path.join(HERE, f"zeroshot_{variant}_raw.jsonl"), encoding="utf-8")]
    z = pd.DataFrame(raw).drop_duplicates("uid", keep="last")
    err = z.reply.astype(str).str.startswith("ERROR").sum()
    print(f"scored rows={len(z)}  api errors={err}  unparsed={z.score.isna().sum() - err}  "
          f"cost=${z.cost.fillna(0).sum():.2f}")
    sc = pd.read_csv(os.path.join(HERE, "scores.csv"))
    sc["group"] = np.where(sc.doc_id.notna(), sc.doc_id.astype(str), "u" + sc.uid.astype(str))
    df = sc[["uid", "part", "y", "group", "MorphEvalHeb"]].merge(
        z[["uid", "score"]].rename(columns={"score": NAME}), on="uid", how="inner")
    metrics = ["MorphEvalHeb", NAME]
    df = df.dropna(subset=[NAME]).reset_index(drop=True)
    print(f"evaluated pairs={len(df)}  " + ", ".join(f"{p}={n}" for p, n in df.part.value_counts().items()))
    res = {"all": analyze.evaluate(df, metrics)}
    for part, g in df.groupby("part"):
        res[part] = analyze.evaluate(g.reset_index(drop=True), metrics)
    for k, r in res.items():
        for m in metrics:
            x = r[m]
            print(f"[{k:9s}] {m:32s} n={x['n']:4d} AUC={x['auc']:.3f} [{x['auc_ci'][0]:.3f},{x['auc_ci'][1]:.3f}] "
                  f"BAcc={x['bacc_cv']:.3f} tau_b={x['tau_b']:.3f}"
                  + (f" p_vs_ours={x['p_vs_ours_holm']:.3g}" if "p_vs_ours_holm" in x else ""))
    print("score distribution y=1:", df[df.y == 1][NAME].mul(4).add(1).round().value_counts().sort_index().to_dict())
    print("score distribution y=0:", df[df.y == 0][NAME].mul(4).add(1).round().value_counts().sort_index().to_dict())
    with open(os.path.join(HERE, f"zeroshot_{variant}_meta_eval.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
