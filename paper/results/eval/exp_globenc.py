"""GlobEnc-style attribution (Modarressi, Fayyaz, Yaghoobzadeh & Pilehvar, NAACL 2022) -- using
their own "norm + residual, no LN decomposition" ablation variant, NOT the full method.

Why this variant, not the full method: GlobEnc's full method decomposes each block's post-LN
output into per-source-token contributions using LayerNorm's own affine structure
(z -> (z - mean(z)) / std(z) * gamma + beta), applied right after each residual sum. It is written
strictly for POST-norm (LN after residual) and never discusses pre-norm or RMSNorm anywhere in the
paper. Our own technical reference (reports/Transformer explainability methods technical
reference.md SS1.2) flags this as an untested risk that may hit a degeneracy analogous to AttCAT's
(docs/experiments.md SS12b) -- the one concrete empirical pre-norm-RMSNorm data point available for
this method family (ALTI-Logit ported to Llama) was NEGATIVE. GlobEnc's OWN published ablation,
however, shows that dropping the LN-decomposition step entirely and keeping only "norm + residual"
(attention weights x value-vector norms, rolled out with the residual identity term) retains most
of the signal: Spearman rho 0.73/0.75/0.66 vs. the full method's 0.77/0.78/0.72 across three tasks
-- a ~5% relative loss for completely sidestepping the risky LN math. That variant needs no
LayerNorm-specific assumptions at all (only attention probabilities, value vectors, and the output
projection -- all well-defined regardless of where normalization sits), so it is what is implemented
here.

Mechanism: at each layer l, the attention sublayer's contribution to residual position i is an
EXACT sum over source positions j -- not an approximation, since NeoBERT's `wo` has no bias and
concatenation over attention heads commutes with summation over source positions:
    attn_output_i = sum_j wo(concat_h(alpha[h,i,j] * v[j,h,:]))
Each term's L2 norm (computed exactly via a per-position head-pair Gram matrix, not a triangle-
inequality approximation) gives a principled "how much did source token j matter to target i" edge
weight, following Kobayashi et al. (2020)'s "attention is not only a weight" insight. Combined with
the residual skip's own norm as a same-position edge, row-normalized into a transition matrix T_l
per layer, and rolled out across all 28 layers via a backward matrix-vector chain from the final CLS
position -- exactly as in standard Attention Rollout (Abnar & Zuidema, 2020). NeoBERT's
feed-forward sublayer is not attributed at all: FFN acts per-position (it cannot mix information
across sequence positions), so it cannot change *which* source tokens contributed to a position's
final vector, only how that position's own existing mixture is further reshaped -- skipping it is
exact with respect to cross-token mixing, not an approximation of it. The model's real hidden
states (including every prior layer's true FFN output) are used throughout, so attention patterns
at every layer are computed on the correct input.

    python exp_globenc.py [N]   -> results/eval/globenc_n{N}.csv
                                    results/eval/globenc_n{N}_words.csv (raw per-word rows)
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
from exp_value_zeroing import words_with_spans, edited_word_idx  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
OUT = os.path.join(R.HERE, f"globenc_n{N}.csv")
OUT_WORDS = os.path.join(R.HERE, f"globenc_n{N}_words.csv")


def layer_transition_matrix(block, x, attention_mask_4d, freqs):
    """T_l[i, j]: row-normalized share of position i's new residual value attributable to source
    position j at this one layer (attention-mixing + residual identity). `x` is the model's real
    hidden state input to this block (includes every prior layer's true FFN output)."""
    H, dh = block.config.num_attention_heads, block.config.dim_head
    L = x.shape[1]
    normed = block.attention_norm(x)
    xqkv = block.qkv(normed).view(1, L, H, 3 * dh)
    v = xqkv[..., 2 * dh:][0]  # [L, H, dh] -- no RoPE needed, RoPE only touches q/k
    _, attn_weights = block._att_block(normed, attention_mask_4d, freqs, True, None, None)
    alpha = attn_weights[0]  # [H, L, L] (query i, key j), already softmaxed

    Wo = block.wo.weight.view(block.wo.weight.shape[0], H, dh)  # [768, H, dh]
    u = torch.einsum("ohd,jhd->jho", Wo, v)             # u[j,h,:] = Wo_h @ v[j,h,:], [L, H, 768]
    G = torch.einsum("jho,jpo->jhp", u, u)              # per-position head-pair Gram matrix, [L, H, H]
    term_norm_sq = torch.einsum("hij,jhp,pij->ij", alpha, G, alpha).clamp_min(0)  # [L, L] exact ||contribution_{i,j}||^2
    edge = term_norm_sq.sqrt()

    resid_norm = x[0].norm(dim=-1)  # [L], the residual skip's own magnitude ||x_l[i]||
    edge = edge + torch.diag(resid_norm)
    return edge / edge.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def globenc_cls_attribution(model, enc, dev):
    """Returns a length-L numpy vector: each input position's rolled-out contribution to the
    model's final CLS representation."""
    m = model.model
    L = enc["input_ids"].shape[1]
    attention_mask_4d = enc["attention_mask"][:, None, None, :]
    freqs = (m.freqs_cos[:L].to(dev), m.freqs_sin[:L].to(dev))

    with torch.no_grad():
        x = m.encoder(enc["input_ids"])
        hidden_states = [x]
        for blk in m.transformer_encoder:
            x, _ = blk(x, attention_mask_4d, freqs, False, None, None)
            hidden_states.append(x)

        running = torch.zeros(L, device=dev)
        running[0] = 1.0  # CLS position, at the final layer's output
        for l in range(len(m.transformer_encoder) - 1, -1, -1):
            T_l = layer_transition_matrix(m.transformer_encoder[l], hidden_states[l], attention_mask_4d, freqs)
            running = running @ T_l
    return running.float().cpu().numpy()


def main():
    d = R.load_bench()
    mafat = d[d.part == "MAFAT-Aug"]
    gold = mafat[(mafat.y == 1) & mafat.method.isna()].drop_duplicates("doc_id").set_index("doc_id").hypothesis
    neg = mafat[(mafat.y == 0) & mafat.doc_id.isin(gold.index)].sample(frac=1, random_state=7)
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    dev = R.device()

    rows, word_rows = [], []
    for r in neg.itertuples():
        if len(rows) >= N:
            break
        edited, n_words = edited_word_idx(gold[r.doc_id], r.hypothesis)
        if not edited or n_words < 5 or len(edited) == n_words:
            continue
        enc = tok(r.premise, r.hypothesis, return_tensors="pt", truncation="only_first", max_length=3072,
                  return_offsets_mapping=True)
        seq = enc.sequence_ids(0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = enc.to(dev)

        hyp_token_idx = [t for t, sid in enumerate(seq) if sid == 1 and offsets[t][0] != offsets[t][1]]
        if len(hyp_token_idx) < 5:
            continue

        with torch.no_grad():
            full_logits = model(**enc).logits[0]
            margin = (full_logits[0] - full_logits[1]).item()
            assert torch.isfinite(full_logits).all(), f"NaN/inf logits for uid={r.uid} -- wrong interpreter/env?"

        scores_all = globenc_cls_attribution(model, enc, dev)
        assert np.isfinite(scores_all).all(), f"NaN/inf GlobEnc scores for uid={r.uid}"
        scores = scores_all[hyp_token_idx]

        spans = words_with_spans(r.hypothesis)
        word_ge = np.full(len(spans), -np.inf)
        wi = 0
        for bi, t in enumerate(hyp_token_idx):
            a, b = offsets[t]
            while wi < len(spans) and spans[wi][2] <= a:
                wi += 1
            if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
                word_ge[wi] = max(word_ge[wi], scores[bi])
        ok = np.isfinite(word_ge)
        if ok.sum() < 5:
            continue
        lab_full = np.array([i in edited for i in range(len(spans))])
        lab = lab_full[ok]
        kept_idx = np.where(ok)[0]
        for wi2, s, is_edited in zip(kept_idx, word_ge[ok], lab):
            word_rows.append({"uid": r.uid, "word_idx": int(wi2), "word": spans[wi2][0],
                               "is_edited": bool(is_edited), "ge_score": float(s)})

        row = {"uid": r.uid, "error_types": r.error_types, "n_words": int(ok.sum()), "n_edited": int(lab.sum()),
               "pred_unfaithful": bool(margin > 0), "chance_top1": float(lab.mean()),
               "ge_top1_hit": bool(lab[np.argmax(word_ge[ok])]),
               "ge_auc": float(roc_auc_score(lab, word_ge[ok])) if 0 < lab.sum() < len(lab) else np.nan}
        rows.append(row)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        pd.DataFrame(word_rows[-int(ok.sum()):]).to_csv(OUT_WORDS, mode="a", header=not os.path.exists(OUT_WORDS),
                                                         index=False)
        top_word = spans[kept_idx[np.argmax(word_ge[ok])]][0]
        print(f"uid={r.uid} n_words={row['n_words']} n_edited={row['n_edited']} "
              f"top1_hit={row['ge_top1_hit']} top_word='{top_word}' auc={row['ge_auc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    if len(df):
        print("\nFINAL n=%d  top1 hit %.3f (chance %.3f)  mean AUC %.3f" %
              (len(df), df.ge_top1_hit.mean(), df.chance_top1.mean(), df.ge_auc.mean()))
    else:
        print("\nNo qualifying rows found.")


if __name__ == "__main__":
    main()
