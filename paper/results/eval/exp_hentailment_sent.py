"""Sentence-level (SummaC-ZS-style) HEntailment baselines on the MorphEvalHeb benchmark.

The two HEntailment checkpoints (see exp_hentailment.py) were trained on sentence pairs, so the fair way
to use them on long articles is the SummaC zero-shot recipe (Laban et al., 2022), exactly as the repo's
SummaC-ZS baseline does it (summary_augmentation/pages/metrics/summac.py):
  split article and summary with the same splitter; score every (article sentence, summary sentence) pair;
  per summary sentence take the max over article sentences; average over summary sentences.
Saved variants per benchmark pair:
  zs_ent      : col-max P(entailment) -> mean       (the repo's SummaC-ZS definition; primary)
  zs_entcon   : col-max [P(ent) - P(con)] -> mean   (original SummaC-ZS score)
  min_ent     : col-max P(entailment) -> min        (worst summary sentence)
Each unique (article sentence, summary sentence) pair is scored once and reused (articles and most
summary sentences repeat across a reference and its corrupted variants).

    python exp_hentailment_sent.py score [hentailment|hebnli]   # -> cache/hentailment_sent_<key>.jsonl
    python exp_hentailment_sent.py analyze                     # -> hentailment_sent_meta_eval.json
Run with ~/.cache/morphevalheb_env/bin/python.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
from run_eval import CACHE, device, load_bench  # noqa: E402
from summary_augmentation.pages.metrics.summac import split_sentences  # noqa: E402

REPOS = {"hentailment": "ronke21/HEntailment-neodictabert", "hebnli": "ronke21/hebnli-neodictabert"}
NAMES = {"hentailment": "HEntailment-SentZS", "hebnli": "HebNLI-SentZS"}


def out_path(key):
    return os.path.join(CACHE, f"hentailment_sent_{key}.jsonl")


def score(key, bs=128, max_len=256):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    d = load_bench()
    path = out_path(key)
    done = set(pd.read_json(path, lines=True).uid) if os.path.exists(path) else set()
    d = d[~d.uid.isin(done)]
    if d.empty:
        print(key, "cached"); return
    tok = AutoTokenizer.from_pretrained(REPOS[key])
    model = AutoModelForSequenceClassification.from_pretrained(REPOS[key], trust_remote_code=True,
                                                               torch_dtype=torch.float32).to(device()).eval()
    print(key, "id2label", model.config.id2label, flush=True)
    items = []
    for r in d.itertuples():
        items.append((r.uid, split_sentences(r.premise), split_sentences(r.hypothesis)))
    uniq = {}
    for _, ds, ss in items:
        for a in ds:
            for s in ss:
                uniq.setdefault((a, s), None)
    pairs = list(uniq)
    print(f"{key}: {len(items)} benchmark pairs, {sum(len(a)*len(b) for _, a, b in items)} sentence pairs, "
          f"{len(pairs)} unique", flush=True)
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]) + len(pairs[i][1]))
    probs = np.zeros((len(pairs), 3), dtype=np.float32)
    t0 = time.time()
    for k in range(0, len(order), bs):
        idx = order[k:k + bs]
        enc = tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx], return_tensors="pt",
                  padding=True, truncation=True, max_length=max_len).to(device())
        with torch.no_grad():
            probs[idx] = torch.softmax(model(**enc).logits.float(), -1).cpu().numpy()
        if (k // bs) % 500 == 0:
            n = k + len(idx)
            el = time.time() - t0
            print(f"  {key} {n}/{len(pairs)}  {el/60:.1f} min, eta {el/n*(len(pairs)-n)/60:.0f} min", flush=True)
    pos = {p: i for i, p in enumerate(pairs)}
    with open(path, "a") as fh:
        for uid, ds, ss in items:
            if not ds or not ss:
                fh.write(json.dumps({"uid": int(uid), "zs_ent": None, "zs_entcon": None, "min_ent": None}) + "\n")
                continue
            P = np.array([[probs[pos[(a, s)]] for s in ss] for a in ds])     # [M doc][N summ][3]
            ent = P[..., 0].max(0)                                            # col-max per summary sentence
            entcon = (P[..., 0] - P[..., 1]).max(0)
            fh.write(json.dumps({"uid": int(uid), "zs_ent": float(ent.mean()),
                                 "zs_entcon": float(entcon.mean()), "min_ent": float(ent.min())}) + "\n")
    print(key, "done", f"{(time.time()-t0)/60:.1f} min", flush=True)


def analyze():
    import analyze as A
    sc = pd.read_csv(os.path.join(HERE, "scores.csv"))[["uid", "part", "y", "doc_id", "error_types", "MorphEvalHeb"]]
    for key in REPOS:
        if not os.path.exists(out_path(key)):
            continue
        r = pd.read_json(out_path(key), lines=True).drop_duplicates("uid", keep="last").set_index("uid")
        for v in ("zs_ent", "zs_entcon", "min_ent"):
            sc[f"{key}:{v}"] = sc.uid.map(r[v])
    sc["group"] = np.where(sc.doc_id.notna(), sc.doc_id.astype(str), "u" + sc.uid.astype(str))
    metrics = ["MorphEvalHeb"] + [c for c in sc.columns if ":" in c]
    res = {"all": A.evaluate(sc, metrics)}
    for part, g in sc.groupby("part"):
        res[part] = A.evaluate(g.reset_index(drop=True), metrics)
    with open(os.path.join(HERE, "hentailment_sent_meta_eval.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    mafat = sc[sc.part == "MAFAT-Aug"]
    for m in metrics:
        a, i, n = res["all"][m], res["MAFAT-Aug"][m], res["mFACT-He"][m]
        t = A.best_t(mafat.y.values, mafat[m].values)
        fl = mafat[m].values < t
        print(f"{m:24s} AUC {a['auc']:.3f} [{a['auc_ci'][0]:.3f},{a['auc_ci'][1]:.3f}] BAcc {a['bacc_cv']:.3f} "
              f"tau_b {a['tau_b']:.3f} | Inj AUC {i['auc']:.3f} BAcc {i['bacc_cv']:.3f} | Nat AUC {n['auc']:.3f} "
              f"BAcc {n['bacc_cv']:.3f} | Inj flags unf {fl[mafat.y == 0].mean():.2f} faithful {fl[mafat.y == 1].mean():.2f}"
              + (f" | p={a['p_vs_ours_holm']:.3g}" if "p_vs_ours_holm" in a else ""))


if __name__ == "__main__":
    if sys.argv[1] == "score":
        for k in (sys.argv[2:] or list(REPOS)):
            score(k)
    else:
        analyze()
