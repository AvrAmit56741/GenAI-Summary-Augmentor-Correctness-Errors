"""Value Zeroing (Mohebbi, Zuidema, Chrupala & Alishahi, EACL 2023) attribution.

For each hypothesis subword token, zero its value vector in every attention head, at every layer
of the network simultaneously (a joint all-layer ablation -- see design note below), rerun the
forward pass, and score by cosine distance between the ablated and clean CLS representation (the
representation NeoBERT's classification head actually reads: hidden_states[:, 0, :] after the
final RMSNorm). Aggregate subword scores to word level by max, same convention as exp_attribution.py.

Design simplification vs. the published method: the paper scores effect on EVERY position i
(a full C_{i,j} matrix, typically computed per layer). We collapse this to i=CLS only, and ablate
at every layer at once instead of one layer at a time, because our classifier is CLS-pooled --
CLS is the only position any downstream computation consumes, so a per-position or per-layer map
would carry information our model never uses. This is a deliberate architecture-specific choice,
not an approximation error.

    python exp_value_zeroing.py [N]   -> results/eval/value_zeroing_smoke_n{N}.csv
                                          results/eval/value_zeroing_smoke_n{N}_words.csv (raw per-word rows)
Hard-capped at N<=5 in this script version (smoke test only; scaling needs explicit sign-off).
"""
import difflib
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
assert N <= 5, "smoke test only -- do not scale past N=5 without explicit sign-off"
OUT = os.path.join(R.HERE, f"value_zeroing_smoke_n{N}.csv")
OUT_WORDS = os.path.join(R.HERE, f"value_zeroing_smoke_n{N}_words.csv")


def words_with_spans(text):
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def edited_word_idx(gold, hyp):
    gw = [w for w, _, _ in words_with_spans(gold)]
    hw = [w for w, _, _ in words_with_spans(hyp)]
    sm = difflib.SequenceMatcher(None, gw, hw, autojunk=False)
    idx = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "insert"):
            idx.update(range(j1, j2))
    return idx, len(hw)


def install_value_zeroing_hooks(model, zero_mask):
    """zero_mask: bool tensor [B, L]; True at (batch row, position) pairs whose value vector is
    zeroed, in every attention head, at every layer, for that forward pass."""
    H = model.config.num_attention_heads
    dh = model.config.dim_head
    m = zero_mask[:, :, None, None].to(torch.float32)

    def hook(module, inputs, output):
        b, l, _ = output.shape
        out = output.view(b, l, H, 3 * dh)
        q, k, v = out[..., :dh], out[..., dh:2 * dh], out[..., 2 * dh:]
        v = v * (1.0 - m.to(v.dtype))
        return torch.cat([q, k, v], dim=-1).view(b, l, 3 * dh * H)

    handles = [block.qkv.register_forward_hook(hook) for block in model.model.transformer_encoder]
    return handles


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
        L = enc["input_ids"].shape[1]

        hyp_token_idx = [t for t, sid in enumerate(seq) if sid == 1 and offsets[t][0] != offsets[t][1]]
        if len(hyp_token_idx) < 5:
            continue

        with torch.no_grad():
            clean_out = model.model(**enc)
            clean_cls = clean_out.last_hidden_state[0, 0, :].clone()
            full_logits = model(**enc).logits[0]
            margin = (full_logits[0] - full_logits[1]).item()
            assert torch.isfinite(full_logits).all(), f"NaN/inf logits for uid={r.uid} -- wrong interpreter/env?"

        CHUNK = 8  # sub-batch size; avoids holding B x L x d activations for B=20-60 at once (OOM on MPS)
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
            score_chunks.append((1.0 - cos).detach().float().cpu().numpy())  # cosine distance
            del batch_enc, ablated_out, ablated_cls, cos
        scores = np.concatenate(score_chunks)
        assert np.isfinite(scores).all(), f"NaN/inf value-zeroing scores for uid={r.uid}"

        spans = words_with_spans(r.hypothesis)
        word_vz = np.full(len(spans), -np.inf)
        wi = 0
        for bi, t in enumerate(hyp_token_idx):
            a, b = offsets[t]
            while wi < len(spans) and spans[wi][2] <= a:
                wi += 1
            if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
                word_vz[wi] = max(word_vz[wi], scores[bi])
        ok = np.isfinite(word_vz)
        if ok.sum() < 5:
            continue
        lab_full = np.array([i in edited for i in range(len(spans))])
        lab = lab_full[ok]
        kept_idx = np.where(ok)[0]
        for wi2, s, is_edited in zip(kept_idx, word_vz[ok], lab):
            word_rows.append({"uid": r.uid, "word_idx": int(wi2), "word": spans[wi2][0],
                               "is_edited": bool(is_edited), "vz_score": float(s)})

        row = {"uid": r.uid, "error_types": r.error_types, "n_words": int(ok.sum()), "n_edited": int(lab.sum()),
               "pred_unfaithful": bool(margin > 0), "chance_top1": float(lab.mean()),
               "vz_top1_hit": bool(lab[np.argmax(word_vz[ok])]),
               "vz_auc": float(roc_auc_score(lab, word_vz[ok])) if 0 < lab.sum() < len(lab) else np.nan}
        rows.append(row)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        pd.DataFrame(word_rows[-int(ok.sum()):]).to_csv(OUT_WORDS, mode="a", header=not os.path.exists(OUT_WORDS),
                                                         index=False)
        top_word = spans[kept_idx[np.argmax(word_vz[ok])]][0]
        print(f"uid={r.uid} n_words={row['n_words']} n_edited={row['n_edited']} "
              f"top1_hit={row['vz_top1_hit']} top_word='{top_word}' auc={row['vz_auc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    if len(df):
        print("\nFINAL n=%d  top1 hit %.3f (chance %.3f)  mean AUC %.3f" %
              (len(df), df.vz_top1_hit.mean(), df.chance_top1.mean(), df.vz_auc.mean()))
    else:
        print("\nNo qualifying rows found.")


if __name__ == "__main__":
    main()
