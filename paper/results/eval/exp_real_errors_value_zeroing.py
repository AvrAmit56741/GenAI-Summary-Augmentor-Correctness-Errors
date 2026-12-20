"""Value Zeroing attribution (same method as exp_value_zeroing.py) applied to REAL model errors
caught by the Gemini error-finder (finder_*multimodel_gemini_openrouter_finder.csv), instead of the
synthetic MAFAT-Aug injected-error benchmark. Mirrors exp_real_errors_attribution.py's data loading
and evidence-span matching exactly, swapping in Value Zeroing's hook-based scoring in place of
gradient x input, for a direct real-vs-synthetic comparison against exp_value_zeroing.py's n=171
synthetic result (94.7% top-1 / AUC 0.824) and exp_real_errors_attribution.py's gxi/abs real-error
result (12% found-in-top5 on the 17 exact-match rows).

    python exp_real_errors_value_zeroing.py
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
from exp_attribution import words_with_spans  # noqa: E402
from exp_real_errors_attribution import find_evidence_words  # noqa: E402
from exp_value_zeroing import install_value_zeroing_hooks  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "real_errors_value_zeroing.csv")
TOPK = 10
CHUNK = 8


def main():
    files = sorted(glob.glob(os.path.join(HERE, "finder_*multimodel_gemini_openrouter_finder.csv")))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    dev = R.device()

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
        L = enc["input_ids"].shape[1]

        hyp_token_idx = [t for t, sid in enumerate(seq) if sid == 1 and offsets[t][0] != offsets[t][1]]
        if len(hyp_token_idx) < 1:
            rows.append({"i": i, "error": "no hypothesis tokens"})
            continue

        with torch.no_grad():
            clean_out = model.model(**enc)
            clean_cls = clean_out.last_hidden_state[0, 0, :].clone()
            full_logits = model(**enc).logits[0]
            margin = (full_logits[0] - full_logits[1]).item()
            assert torch.isfinite(full_logits).all(), f"NaN/inf logits for i={i} -- wrong interpreter/env?"

        score_chunks = []
        for c0 in range(0, len(hyp_token_idx), CHUNK):
            chunk_tok_idx = hyp_token_idx[c0:c0 + CHUNK]
            b = len(chunk_tok_idx)
            batch_enc = {k: v.repeat(b, 1) for k, v in enc.items()}
            zero_mask = torch.zeros(b, L, dtype=torch.bool, device=dev)
            for bi, t in enumerate(chunk_tok_idx):
                zero_mask[bi, t] = True

            handles = install_value_zeroing_hooks(model, zero_mask)
            try:
                with torch.no_grad():
                    ablated_out = model.model(**batch_enc)
            finally:
                for h in handles:
                    h.remove()
            ablated_cls = ablated_out.last_hidden_state[:, 0, :]
            cos = F.cosine_similarity(ablated_cls, clean_cls.unsqueeze(0).expand_as(ablated_cls), dim=-1)
            score_chunks.append((1.0 - cos).detach().float().cpu().numpy())
            del batch_enc, ablated_out, ablated_cls, cos
        scores = np.concatenate(score_chunks)
        assert np.isfinite(scores).all(), f"NaN/inf value-zeroing scores for i={i}"

        spans = words_with_spans(r.generative_summary)
        words = [w for w, _, _ in spans]
        word_vz = np.full(len(spans), -np.inf)
        wi = 0
        for bi, t in enumerate(hyp_token_idx):
            a, b = offsets[t]
            while wi < len(spans) and spans[wi][2] <= a:
                wi += 1
            if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
                word_vz[wi] = max(word_vz[wi], scores[bi])
        ok = np.isfinite(word_vz)
        idxs = np.arange(len(spans))[ok]
        order = np.argsort(-word_vz[ok])
        ranked = [int(idxs[j]) for j in order]

        evidence_idx, exact = find_evidence_words(r.generative_summary, r.evidence_from_summary, spans)
        evidence_idx = [j for j in evidence_idx if j in set(idxs.tolist())]
        best_rank = min((ranked.index(j) for j in evidence_idx if j in ranked), default=None)
        top5 = [(words[j], j in evidence_idx) for j in ranked[:5]]

        rows.append({
            "i": i, "doc_id": r.doc_id, "error_name": r.correctness_error_name,
            "margin": float(margin), "pred_unfaithful": bool(margin > 0),
            "n_words": int(ok.sum()), "n_evidence_words": len(evidence_idx), "evidence_exact_match": exact,
            "best_evidence_rank": best_rank, "found_in_top5": best_rank is not None and best_rank < 5,
            "found_in_top10": best_rank is not None and best_rank < TOPK,
            "top5_words": top5,
        })
        pd.DataFrame([rows[-1]]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(f"{i:3d}  margin={margin:+6.2f}  pred_unfaithful={margin>0!s:5}  "
              f"best_rank={best_rank}  n_ev_words={len(evidence_idx)}  {r.correctness_error_name[:50]}", flush=True)

    out = pd.DataFrame(rows)
    ok = out[out.best_evidence_rank.notna()] if "best_evidence_rank" in out else out
    print(f"\nFINAL n={len(out)}  usable={len(ok)}")
    if len(ok):
        print(f"pred_unfaithful rate: {out.pred_unfaithful.mean():.3f}")
        print(f"found_in_top5 rate: {ok.found_in_top5.mean():.3f}  found_in_top10 rate: {ok.found_in_top10.mean():.3f}")


if __name__ == "__main__":
    main()
