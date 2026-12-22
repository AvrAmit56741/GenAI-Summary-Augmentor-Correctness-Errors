"""Does sentence-level scoring (worst sentence) fix single-error recall?

Paper Limitations: when a faithful summary differs by ONE minimally edited word, whole-summary MorphEvalHeb flags only
12% [8, 19] at a 5% false-alarm rate (exp_single_edit_baselines.py). §12i found that sentence-level input removes the
negation masking of whole-summary attribution. Here we score each summary sentence separately against the full article
and aggregate by the WORST sentence:

  whole      : binary verifier on (article, full summary)            -> P(faithful)                [paper setting]
  sent_min   : binary verifier on (article, each sentence)           -> min_s P(faithful | s)
  ml_max     : multilabel detector (Setup 2) on (article, sentence)  -> 1 - max_s max_family p(family | s)

Same items as exp_single_edit_baselines.py (gold = faithful reference, single = gold with one wrong word,
multi = an Injected negative of the same article). Threshold per method = 5th percentile of its gold scores (5% FA).

    python exp_sentence_level.py score     -> cache/sentence_level.jsonl (resumable)
    python exp_sentence_level.py analyze   -> sentence_level_summary.csv, sentence_level_by_kind.csv
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
from exp_single_edit_baselines import items  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache", "sentence_level.jsonl")
BIN, ML = "NLI-hebrew-binary-correctness-metric", "hebrew-multilabel-correctness-error-detection"


def key(model, doc, text):
    return hashlib.sha1(f"{model}|{doc}|{text}".encode()).hexdigest()


def score(bs=4):
    import torch
    it = items()
    done = {}
    if os.path.exists(CACHE):
        for j in map(json.loads, open(CACHE)):
            done[j["k"]] = j
    todo = []                                    # (model, doc, premise, text)
    for r in it.itertuples():
        for ver in ["gold", "single", "multi"]:
            txt = getattr(r, ver)
            if not isinstance(txt, str):
                continue
            todo.append((BIN, r.doc_id, r.premise, txt))             # whole summary
            for s in R.split_claims(txt):
                todo.append((BIN, r.doc_id, r.premise, s))
                todo.append((ML, r.doc_id, r.premise, s))
    uniq = {}
    for m, doc, prem, t in todo:
        k = key(m, doc, t)
        if k not in done:
            uniq[k] = (m, doc, prem, t)
    print(f"items {len(it)} | scoring calls {len(todo)} | unique to run {len(uniq)}", flush=True)
    t0 = time.time()
    for model in [BIN, ML]:
        jobs = [(k, v) for k, v in uniq.items() if v[0] == model]
        if not jobs:
            continue
        tok, mdl = R.load_cls(model)
        for i in range(0, len(jobs), bs):
            chunk = jobs[i:i + bs]
            enc = tok([v[2] for _, v in chunk], [v[3] for _, v in chunk], return_tensors="pt", padding=True,
                      truncation="only_first", max_length=3072).to(R.device())
            with torch.no_grad():
                lg = mdl(**enc).logits.float().cpu()
            with open(CACHE, "a") as fh:
                for (k, v), l in zip(chunk, lg):
                    if model == BIN:
                        val = float(torch.softmax(l, -1)[1])                  # index 1 = entailment = faithful
                    else:
                        val = float(1 - torch.sigmoid(l).max())               # 1 - max family probability
                    fh.write(json.dumps({"k": k, "model": model, "v": val}) + "\n")
            if (i // bs) % 25 == 0:
                print(f"  {model[:22]} {i + len(chunk)}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
        del mdl


def analyze():
    from exp_multisource import wilson
    it = items()
    c = {j["k"]: j["v"] for j in map(json.loads, open(CACHE))}
    rows = []
    for r in it.itertuples():
        for ver in ["gold", "single", "multi"]:
            txt = getattr(r, ver)
            if not isinstance(txt, str):
                continue
            sents = R.split_claims(txt)
            try:
                rows.append({"unit_id": r.unit_id, "kind": r.kind, "doc_id": r.doc_id, "version": ver,
                             "whole": c[key(BIN, r.doc_id, txt)],
                             "sent_min": min(c[key(BIN, r.doc_id, s)] for s in sents),
                             "ml_max": min(c[key(ML, r.doc_id, s)] for s in sents)})
            except KeyError:
                pass
    d = pd.DataFrame(rows)
    p = d.pivot_table(index=["unit_id", "kind", "doc_id"], columns="version", values=["whole", "sent_min", "ml_max"])
    out, kinds = [], []
    rng = np.random.default_rng(0)
    for meth in ["whole", "sent_min", "ml_max"]:
        g = p[meth].dropna(subset=["gold", "single"])
        thr = np.quantile(g.gold, 0.05)
        for ver in ["single", "multi"]:
            x = g.dropna(subset=[ver])
            k = int((x[ver] < thr).sum())
            lo, hi = wilson(k, len(x))
            out.append({"method": meth, "version": ver, "n": len(x), "threshold": thr, "flagged": k / len(x),
                        "ci_lo": lo, "ci_hi": hi, "scored_below_gold": float((x[ver] < x.gold).mean())})
        kinds.append(g.assign(f=g.single < thr).groupby(level="kind").f.mean().rename(meth))
    t = pd.DataFrame(out)
    # paired bootstrap (resample articles) for single-error flag rate: sent_min - whole, ml_max - whole
    g = {m: p[m].dropna(subset=["gold", "single"]) for m in ["whole", "sent_min", "ml_max"]}
    docs = g["whole"].index.get_level_values("doc_id").unique().to_numpy()
    diffs = {"sent_min": [], "ml_max": []}
    for _ in range(2000):
        s = rng.choice(docs, len(docs))
        fr = {}
        for m in g:
            x = pd.concat([g[m].xs(dd, level="doc_id") for dd in s])
            fr[m] = (x.single < np.quantile(x.gold, 0.05)).mean()
        for m in diffs:
            diffs[m].append(fr[m] - fr["whole"])
    for m, v in diffs.items():
        lo, hi = np.percentile(v, [2.5, 97.5])
        print(f"single-error flag rate {m} - whole: 95% CI [{lo:+.3f}, {hi:+.3f}] (articles resampled, thresholds refit)")
    t.to_csv(os.path.join(HERE, "sentence_level_summary.csv"), index=False)
    k = pd.concat(kinds, axis=1)
    k.to_csv(os.path.join(HERE, "sentence_level_by_kind.csv"))
    print(t.round(3).to_string(index=False))
    print("\nsingle-error flagged by kind:\n", k.round(2))


if __name__ == "__main__":
    {"score": score, "analyze": analyze}[sys.argv[1]]()
