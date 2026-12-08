"""HEntailment baselines (Keinan & Tsarfaty, arXiv 2611.37176) on the MorphEvalHeb benchmark.

Two public 3-way Hebrew NLI checkpoints on the same NeoDictaBERT backbone as MorphEvalHeb:
    ronke21/HEntailment-neodictabert   (HEntailment, 5 native sources pooled; labels 0 ent, 1 contra, 2 neutral)
    ronke21/hebnli-neodictabert        (HebNLI; labels 0 היסק=entailment, 1 סתירה=contradiction, 2 ניטרלי=neutral)
Their modeling_neobert.py is byte-identical to dicta-il/neodictabert's (checked with diff, 2026-12-08).

Zero-shot, same input as our binary verifier in run_eval.py: (article, summary) sentence pair, truncation to
3,072 tokens, length-sorted batches. Score = P(entailment) (higher = more faithful); 1 - P(contradiction) is
kept as a variant. Both checkpoints were trained on sentence-level pairs, so full articles are out of
distribution for them -- that is the comparison reviewers will ask for, not a tuned setting.

    python exp_hentailment.py score      # -> cache/hentailment_probs.jsonl (jsonl, so run_eval.py merge ignores it)
    python exp_hentailment.py analyze    # -> hentailment_meta_eval.json, hentailment_per_family.csv
Run with ~/.cache/morphevalheb_env/bin/python.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_eval import CACHE, device, load_bench  # noqa: E402

MODELS = {
    "HEntailment (NeoDictaBERT)": ("ronke21/HEntailment-neodictabert", "hentailment"),
    "HebNLI (NeoDictaBERT)": ("ronke21/hebnli-neodictabert", "hebnli"),
}
PROBS = os.path.join(CACHE, "hentailment_probs.jsonl")


def score(max_len=3072, bs=4):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    d = load_bench()
    for col, (repo, key) in MODELS.items():
        done = (pd.read_json(PROBS, lines=True).query("model == @key").uid
                if os.path.exists(PROBS) else pd.Series([], dtype=int))
        todo = d[~d.uid.isin(done)]
        if todo.empty:
            print(col, "cached"); continue
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForSequenceClassification.from_pretrained(repo, trust_remote_code=True,
                                                                   torch_dtype=torch.float32).to(device()).eval()
        print(col, "id2label", model.config.id2label, "| todo", len(todo), flush=True)
        todo = todo.assign(_l=todo.premise.str.len() + todo.hypothesis.str.len()).sort_values("_l")
        t0 = time.time()
        for i in range(0, len(todo), bs):
            b = todo.iloc[i:i + bs]
            enc = tok(list(b.premise), list(b.hypothesis), return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len).to(device())
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
            with open(PROBS, "a") as fh:
                for u, row in zip(b.uid, p):
                    fh.write(json.dumps({"model": key, "uid": int(u), "p_ent": float(row[0]),
                                         "p_con": float(row[1]), "p_neu": float(row[2])}) + "\n")
            if (i // bs) % 50 == 0:
                n = i + len(b)
                print(f"  {key} {n}/{len(todo)}  {(time.time() - t0) / n:.2f}s/pair", flush=True)
        del model
        if device() == "mps":
            torch.mps.empty_cache()


def analyze():
    import analyze as A
    sc = pd.read_csv(os.path.join(HERE, "scores.csv"))[["uid", "part", "y", "doc_id", "error_types", "MorphEvalHeb"]]
    pr = pd.read_json(PROBS, lines=True).drop_duplicates(["model", "uid"], keep="last")
    for _, (repo, key) in MODELS.items():
        m = pr[pr.model == key].set_index("uid")
        sc[f"{key}:P(ent)"] = sc.uid.map(m.p_ent)
        sc[f"{key}:1-P(con)"] = sc.uid.map(1 - m.p_con)
        sc[f"{key}:argmax=ent"] = sc.uid.map(pd.Series(
            (m[["p_ent", "p_con", "p_neu"]].values.argmax(1) == 0).astype(float), index=m.index))
    sc["group"] = np.where(sc.doc_id.notna(), sc.doc_id.astype(str), "u" + sc.uid.astype(str))
    metrics = ["MorphEvalHeb"] + [c for c in sc.columns if ":" in c]
    res = {"all": A.evaluate(sc, metrics)}
    for part, g in sc.groupby("part"):
        res[part] = A.evaluate(g.reset_index(drop=True), metrics)
    # label distribution of argmax predictions, faithful vs unfaithful
    dist = {}
    for _, (repo, key) in MODELS.items():
        m = pr[pr.model == key].set_index("uid")
        lab = pd.Series(np.array(["ent", "con", "neu"])[m[["p_ent", "p_con", "p_neu"]].values.argmax(1)], index=m.index)
        t = sc.set_index("uid").assign(pred=lab)
        dist[key] = {part: {("faithful" if y else "unfaithful"): g.pred.value_counts(normalize=True).round(3).to_dict()
                            for y, g in gp.groupby("y")} for part, gp in t.groupby("part")}
    res["argmax_label_distribution"] = dist
    with open(os.path.join(HERE, "hentailment_meta_eval.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    # per-family detection on MAFAT-Aug negatives (same rule as analyze.py: threshold maximising BAcc on MAFAT-Aug)
    mafat = sc[sc.part == "MAFAT-Aug"].reset_index(drop=True)
    neg = mafat[(mafat.y == 0) & mafat.error_types.notna()].copy()
    neg["fams"] = neg.error_types.str.split(",").apply(lambda xs: {x.strip() for x in xs})
    rows = []
    for m in [c for c in metrics if c == "MorphEvalHeb" or c.endswith("P(ent)")]:
        t = A.best_t(mafat.y.values, mafat[m].values)
        flagged = neg[m].values < t
        for f in sorted(set().union(*neg.fams)):
            sel = neg.fams.apply(lambda s: f in s).values
            rows.append({"metric": m, "family": f, "n": int(sel.sum()), "detection_rate": float(flagged[sel].mean())})
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "hentailment_per_family.csv"), index=False)

    for m in metrics:
        a, i, n = res["all"][m], res["MAFAT-Aug"][m], res["mFACT-He"][m]
        print(f"{m:34s} AUC {a['auc']:.3f} [{a['auc_ci'][0]:.3f},{a['auc_ci'][1]:.3f}] BAcc {a['bacc_cv']:.3f} "
              f"tau_b {a['tau_b']:.3f} | Inj AUC {i['auc']:.3f} BAcc {i['bacc_cv']:.3f} | Nat AUC {n['auc']:.3f} "
              f"BAcc {n['bacc_cv']:.3f}" + (f" | p={a['p_vs_ours_holm']:.3g}" if "p_vs_ours_holm" in a else ""))
    print(json.dumps(dist, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"score": score, "analyze": analyze}[sys.argv[1]]()
