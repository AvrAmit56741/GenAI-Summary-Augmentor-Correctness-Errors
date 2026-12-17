"""Causal walk: why does the model's representation route information INTO one word, and through
which other words / layers does that routing happen? Adapted from a sibling project's
TransformerTokenAttributor.causal_walk (an internal URL-classifier explainability tool, not reused
here -- the algorithm is reimplemented fresh, for a different model and task, from published
interpretability ideas: ablation-based causal mediation via attention-key hiding, source-sweep by
occlusion). See docs/experiments.md SS12 for why this exists and what it replaces.

IMPORTANT ARCHITECTURE FINDING (checked before writing this): the sibling project's "last-layer
AttCAT" contribution metric (attention-received x grad-dot-activation) is mathematically degenerate
on this model. NeoBERT pools via the CLS token only (`hidden_states[:, 0, :]`), and every non-CLS
position's hidden state at every layer reaches the pooled representation ONLY through a chain of
RMSNorm (scale-invariant) gates -- so grad_x(margin) . x is provably ~0 for every non-CLS position,
at every layer (verified empirically: exact 1e-9-scale noise, not small-but-real). AttCAT's
activation x gradient trick is therefore not just "worse" here, it is the wrong tool for any
CLS-pooled pre-norm (RMSNorm/LayerNorm-pre) encoder. This script does NOT use gradients at all: the
"contribution" it walks is the target word's own ATTENTION RECEIVED at a chosen layer (summed over
heads and query positions, over the target's token span) -- a well-defined, intervenable,
gradient-free quantity. This traces attention-flow TO the target, not a gradient-verified causal
chain to the decision; see the module docstring's honesty note below before citing this as "the"
causal explanation.

Method (three ablation-based measurements, all against the target's attention-received contribution):
  1. Source sweep: mask each other word out of the attention (leave-one-out, like exp_attribution's
     occlusion idea) and keep the words whose masking costs the target the most attention.
  2. Entry layers: for the strongest source, hide its key from every other token from layer L onward,
     for each L; the loss that appears between consecutive L is the influence entering at that layer.
  3. Direct or relayed: the same hiding applied to the target's OWN query only gives the direct share;
     the remainder is relayed through some other token, found by hiding the source from one candidate's
     query at a time.

    python exp_causal_walk.py <uid> <target_word_index>   # single example, prints the full walk
    python exp_causal_walk.py <uid> auto                   # target = the word exp_attribution.py's
                                                             # |gxi| ranks #1 (for linking the two)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
from exp_attribution import edited_word_idx, words_with_spans  # noqa: E402

LAST_LAYER = -1  # which attentions[] entry defines "contribution" (attention received)
MAX_SOURCES = 3
SOURCE_MIN_LOSS = 0.08
VIA_CANDIDATES = 10
INDIRECT_MIN_SHARE = 0.30


def encode_with_words(tok, dev, premise, hypothesis):
    enc = tok(premise, hypothesis, return_tensors="pt", truncation="only_first", max_length=3072,
              return_offsets_mapping=True)
    seq = enc.sequence_ids(0)
    offsets = enc.pop("offset_mapping")[0].tolist()
    spans = words_with_spans(hypothesis)
    # map each hypothesis word -> its token positions (sequence id 1 only)
    word_positions = [[] for _ in spans]
    wi = 0
    for t, (sid, (a, b)) in enumerate(zip(seq, offsets)):
        if sid != 1 or a == b:
            continue
        while wi < len(spans) and spans[wi][2] <= a:
            wi += 1
        if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
            word_positions[wi].append(t)
    words = [w for w, _, _ in spans]
    return enc.to(dev), word_positions, words


def forward_with_hidden_keys(model, enc, hidden_keys_by_layer=None):
    """A forward pass that optionally zeroes+renormalizes chosen attention keys at chosen layers.
    hidden_keys_by_layer: {layer_idx (0-based, counting encoder blocks): [(query_rows or None, key_positions)]}.
    Implemented by monkeypatching NeoBERT's EncoderBlock._att_block for the duration of this call --
    the model's custom remote code computes attention manually (no HF AttentionInterface registry to
    hook into), so this intercepts it directly rather than via captum/transformers' generic machinery."""
    blocks = model.model.transformer_encoder
    originals = [b._att_block for b in blocks]

    def make_patched(block, layer_idx, original):
        def patched(x, attention_mask, freqs_cis, output_attentions, max_seqlen=None, cu_seqlens=None):
            batch_size, seq_len, _ = x.shape
            xq, xk, xv = block.qkv(x).view(
                batch_size, seq_len, block.config.num_attention_heads, block.config.dim_head * 3
            ).chunk(3, axis=-1)
            from transformers.models.auto.modeling_auto import AutoModel  # noqa: F401  (import kept local; unused, avoids lint-only import removal)
            import importlib
            neobert_mod = importlib.import_module(type(model.model).__module__)
            xq, xk = neobert_mod.apply_rotary_emb(xq, xk, freqs_cis)
            attn_weights = xq.permute(0, 2, 1, 3) @ xk.permute(0, 2, 3, 1) / (xq.size(-1) ** 0.5)
            if attention_mask is not None:
                attn_weights = attn_weights * attention_mask
            attn_weights = attn_weights.softmax(-1)
            spec = (hidden_keys_by_layer or {}).get(layer_idx)
            if spec:
                for query_rows, key_positions in spec:
                    key_count = attn_weights.shape[-1]
                    rows = [p for p in range(key_count) if p not in key_positions] if query_rows is None else list(query_rows)
                    ridx = torch.tensor(rows, device=attn_weights.device)
                    kidx = torch.tensor(list(key_positions), device=attn_weights.device)
                    attn_weights[:, :, ridx[:, None], kidx[None, :]] = 0.0
                    s = attn_weights[:, :, ridx, :].sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    attn_weights[:, :, ridx, :] = attn_weights[:, :, ridx, :] / s
            attn = attn_weights @ xv.permute(0, 2, 1, 3)
            attn = attn.transpose(1, 2)
            return block.wo(attn.reshape(batch_size, seq_len, block.config.num_attention_heads * block.config.dim_head)), attn_weights
        return patched

    for i, b in enumerate(blocks):
        b._att_block = make_patched(b, i, originals[i])
    try:
        with torch.no_grad():
            out = model(**enc, output_attentions=True, output_hidden_states=False)
    finally:
        for b, orig in zip(blocks, originals):
            b._att_block = orig
    return out


def target_contribution(model, enc, target_positions, hidden_keys=None):
    out = forward_with_hidden_keys(model, enc, hidden_keys)
    att = out.attentions[LAST_LAYER][0].mean(dim=(0, 1))  # [T]: mean over heads, queries (received as key)
    margin = float(out.logits[0, 0] - out.logits[0, 1])
    return float(att[target_positions].sum().item()), margin


def masked_contribution_losses(model, enc, target_positions, candidate_word_positions, full_contrib):
    base_mask = enc["attention_mask"].clone()
    losses = []
    for positions in candidate_word_positions:
        m = base_mask.clone()
        m[0, positions] = 0
        enc2 = dict(enc)
        enc2["attention_mask"] = m
        c, _ = target_contribution(model, enc2, target_positions)
        losses.append((full_contrib - c) / abs(full_contrib) if full_contrib != 0 else 0.0)
    return losses


def run_walk(model, enc, words, word_positions, target_idx, layer_count):
    target_positions = word_positions[target_idx]
    full_contrib, margin = target_contribution(model, enc, target_positions)
    print(f"target word = {words[target_idx]!r} (idx {target_idx})  attention-received contribution = {full_contrib:.4f}  margin={margin:.3f}")
    candidates = [i for i in range(len(words)) if i != target_idx and word_positions[i] and words[i]]
    losses = masked_contribution_losses(model, enc, target_positions, [word_positions[i] for i in candidates], full_contrib)
    ranked = sorted(zip(candidates, losses), key=lambda p: p[1], reverse=True)
    sources = [(i, l) for i, l in ranked[:MAX_SOURCES] if l > SOURCE_MIN_LOSS]
    print(f"  top candidates by attention-loss-when-masked: {[(words[i], round(l,3)) for i,l in ranked[:6]]}")
    if not sources:
        print("  no source cleared the threshold -- this word's attention is not strongly routed through any single other word")
        return
    for src_idx, loss in sources:
        src_pos = word_positions[src_idx]
        cumulative = []
        for first_hidden_layer in range(layer_count):
            spec = {layer: [(None, src_pos)] for layer in range(first_hidden_layer, layer_count)}
            c, _ = target_contribution(model, enc, target_positions, spec)
            cumulative.append(c)
        cumulative.append(full_contrib)
        total_effect = full_contrib - cumulative[0]
        entry_shares = [(cumulative[l + 1] - cumulative[l]) / total_effect if total_effect != 0 else 0.0
                        for l in range(layer_count)]
        direct_hidden, _ = target_contribution(model, enc, target_positions,
                                                {layer: [(list(target_positions), src_pos)] for layer in range(layer_count)})
        direct_share = (full_contrib - direct_hidden) / total_effect if total_effect != 0 else 0.0
        print(f"\n  SOURCE: {words[src_idx]!r} (idx {src_idx}, loss-when-masked={loss:.3f}, "
              f"total attention-effect={total_effect:.4f})")
        top_layers = sorted(range(layer_count), key=lambda l: entry_shares[l], reverse=True)[:3]
        print(f"    entry layers (where this source's influence enters): "
              + ", ".join(f"L{l+1}={entry_shares[l]:.2f}" for l in top_layers if entry_shares[l] > 0.1))
        print(f"    direct share (source -> target's own query, all layers): {direct_share:.2f}  "
              f"(relayed share: {1-direct_share:.2f})")
        if total_effect != 0 and (1 - direct_share) > INDIRECT_MIN_SHARE:
            via_candidates = [i for i, _ in ranked if i != src_idx][:VIA_CANDIDATES]
            best = None
            for cand in via_candidates:
                relayed, _ = target_contribution(model, enc, target_positions,
                                                   {layer: [(list(word_positions[cand]), src_pos)] for layer in range(layer_count)})
                share = (full_contrib - relayed) / total_effect
                if best is None or share > best[1]:
                    best = (cand, share)
            if best:
                print(f"    strongest relay token: {words[best[0]]!r} (share of effect ={best[1]:.2f})")


def main():
    uid = int(sys.argv[1])
    target_arg = sys.argv[2]
    d = R.load_bench()
    mafat = d[d.part == "MAFAT-Aug"]
    gold = mafat[(mafat.y == 1) & mafat.method.isna()].drop_duplicates("doc_id").set_index("doc_id").hypothesis
    r = mafat[mafat.uid == uid].iloc[0]
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    dev = R.device()
    enc, word_positions, words = encode_with_words(tok, dev, r.premise, r.hypothesis)
    layer_count = model.config.num_hidden_layers

    edited, _ = edited_word_idx(gold[r.doc_id], r.hypothesis)
    print(f"uid={uid}  error_types={r.error_types}  edited word indices -> {[words[i] for i in sorted(edited)]}")

    if target_arg == "auto":
        target_idx = sorted(edited)[0]
    else:
        target_idx = int(target_arg)
    run_walk(model, enc, words, word_positions, target_idx, layer_count)


if __name__ == "__main__":
    main()
