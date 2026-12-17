"""Gradient x input attribution (same method as exp_attribution.py) applied to REAL model errors
caught by the Gemini error-finder (finder_*multimodel_gemini_openrouter_finder.csv), instead of the
synthetic MAFAT-Aug injected-error benchmark. Motivation: on the synthetic benchmark, most error
types only ever occur bundled with several other injected types in the same hypothesis, and
sentence_negation systematically dominates/masks the other type's own attribution signal whenever
it co-occurs (see docs/experiments.md SS12c). Real generation errors are not co-injected with other
errors, so this sidesteps that confound entirely -- at the cost of having no fixed-taxonomy label
and no exact word-level diff, only a free-text error description + an evidence span.

For each finder row: (premise, generative_summary) -> NLI-hebrew-binary-correctness-metric,
gradient x input attribution toward the contradiction-vs-entailment margin, word-level aggregation
over generative_summary words only. "Found" = the evidence_from_summary span's own words are not
in the top-K attributed words.

    python exp_real_errors_attribution.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
from exp_attribution import words_with_spans  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "real_errors_attribution.csv")
TOPK = 10


def find_evidence_words(summary, evidence, spans):
    """Map the evidence_from_summary free-text span onto word indices in `spans` (from
    words_with_spans(summary)). Exact substring match first; falls back to the longest word
    n-gram shared between evidence and summary if the judge paraphrased slightly."""
    ev = evidence.strip()
    pos = summary.find(ev)
    if pos == -1:
        # fallback: match on the evidence's own words that literally occur in the summary
        ev_words = set(ev.split())
        hits = [i for i, (w, a, b) in enumerate(spans) if w.strip(".,:;()\"'") in ev_words]
        return hits, False
    end = pos + len(ev)
    hits = [i for i, (w, a, b) in enumerate(spans) if a < end and b > pos]
    return hits, True


def main():
    files = sorted(glob.glob(os.path.join(HERE, "finder_*multimodel_gemini_openrouter_finder.csv")))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    dev = R.device()

    emb_layer = model.model.encoder
    captured = {}

    def hook(_, __, out):
        out.retain_grad()
        captured["emb"] = out

    emb_layer.register_forward_hook(hook)

    rows = []
    for i, r in d.iterrows():
        try:
            enc = tok(r.premise, r.generative_summary, return_tensors="pt", truncation="only_first",
                      max_length=3072, return_offsets_mapping=True)
        except Exception as e:
            rows.append({"i": i, "error": f"tokenize failed: {e}"})
            continue
        seq = enc.sequence_ids(0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        if 1 not in seq:
            rows.append({"i": i, "error": "hypothesis fully truncated"})
            continue
        enc = enc.to(dev)
        model.zero_grad()
        logits = model(**enc).logits[0]
        margin = logits[0] - logits[1]
        margin.backward()
        e = captured["emb"]
        gxi = (e.grad[0] * e[0]).sum(-1).detach().float().cpu().numpy()

        spans = words_with_spans(r.generative_summary)
        words = [w for w, _, _ in spans]
        word_abs = np.full(len(spans), -np.inf)
        wi = 0
        for t, (sid, (a, b)) in enumerate(zip(seq, offsets)):
            if sid != 1 or a == b:
                continue
            while wi < len(spans) and spans[wi][2] <= a:
                wi += 1
            if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
                word_abs[wi] = max(word_abs[wi], abs(gxi[t]))
        ok = np.isfinite(word_abs)
        idxs = np.arange(len(spans))[ok]
        order = np.argsort(-word_abs[ok])
        ranked = [int(idxs[j]) for j in order]

        evidence_idx, exact = find_evidence_words(r.generative_summary, r.evidence_from_summary, spans)
        evidence_idx = [i for i in evidence_idx if i in set(idxs.tolist())]
        best_rank = min((ranked.index(i) for i in evidence_idx if i in ranked), default=None)
        top5 = [(words[j], j in evidence_idx) for j in ranked[:5]]

        rows.append({
            "i": i, "doc_id": r.doc_id, "error_name": r.correctness_error_name,
            "margin": float(margin.item()), "pred_unfaithful": bool(margin.item() > 0),
            "n_words": int(ok.sum()), "n_evidence_words": len(evidence_idx), "evidence_exact_match": exact,
            "best_evidence_rank": best_rank, "found_in_top5": best_rank is not None and best_rank < 5,
            "found_in_top10": best_rank is not None and best_rank < TOPK,
            "top5_words": top5,
        })
        print(f"{i:3d}  margin={float(margin.item()):+6.2f}  pred_unfaithful={margin.item()>0!s:5}  "
              f"best_rank={best_rank}  n_ev_words={len(evidence_idx)}  {r.correctness_error_name[:50]}", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    ok = out[out.best_evidence_rank.notna()] if "best_evidence_rank" in out else out
    print(f"\nFINAL n={len(out)}  usable={len(ok)}")
    if len(ok):
        print(f"pred_unfaithful rate: {out.pred_unfaithful.mean():.3f}")
        print(f"found_in_top5 rate: {ok.found_in_top5.mean():.3f}  found_in_top10 rate: {ok.found_in_top10.mean():.3f}")


if __name__ == "__main__":
    main()
