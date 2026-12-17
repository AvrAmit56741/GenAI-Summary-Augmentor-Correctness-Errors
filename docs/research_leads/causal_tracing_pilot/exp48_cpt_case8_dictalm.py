"""
CPT pilot (Causal Path Tracing, Jo et al. NeurIPS 2026, https://github.com/Jo-won/CausalPathTracing) --
ported from scratch to DictaLM-3.0-1.7B-Instruct (Qwen3 architecture: RMSNorm, SwiGLU MLP, GQA) for case 8
(morphological_connective_confusion). The released CPT code only supports GPT2 and GPT-NeoX/Pythia module
layouts; neither matches Qwen3, so this is a new architecture port, not a reuse of their code.

DEVIATIONS FROM THE PAPER (read before trusting any result below):
  1. COARSE GRANULARITY: the paper unfolds each block into 2H+2 per-head path nodes (H=16 for this model,
     so n=34/block). This pilot uses a COARSE 4-node decomposition per block instead: {residual-only,
     attention-only (all 16 heads combined), MLP-only, attention+MLP}. This still yields an exact additive
     decomposition (verified below, see comp_err) but does NOT resolve which individual attention head is
     causal -- only whether attention-as-a-whole vs MLP-as-a-whole dominates, per block. Chosen because full
     per-head granularity (n=34, D=28) is far past anything the paper itself tested (their largest, Pythia-1b,
     is n=10, D=16 and already took ~52 CPU-minutes per their Table C) and a single-pilot time budget does
     not support it.
  2. NO CROSS-BLOCK CAUSAL REFERENCING (the paper's Algorithm 2 / Theorem 2): this pilot runs Definition 7's
     necessity+sufficiency+minimality search PER BLOCK INDEPENDENTLY, holding every other block at its real
     (uncorrupted) computation. This is exactly the "backward chaining, no causal referencing" baseline the
     paper itself (Table 1, Remark 1) identifies as feasible-but-NOT-reliable -- Theorem 2's near-1.0
     reliability guarantee requires the union-based cross-block chaining, which was not implemented here.
     Results below are per-block necessity/sufficiency signals, not a certified end-to-end causal path.
  3. SHORT CONTEXT: uses only the real article's own local prefix (REAL_PREFIX from exp35), fed as a raw
     continuation (no chat template, no full ~1500-token article), to keep a 28-layer trace tractable. This
     is NOT the same context as exp35's H1b (full article + prefix, margin +0.29) -- the margin here will
     likely differ; reported explicitly below rather than assumed.
  4. 2-WAY FORCED CHOICE, not full-vocab argmax: "the decision" = which of the two single divergence tokens
     (" שהוא" correct vs " והוא" error) has the higher logit, exactly mirroring how the CPT paper itself scores
     against the IOI ground-truth circuit (Appendix G.8: a 2-way name choice, not a 151936-way vocab argmax).
  5. Resampling intervention uses 5 random-token resamples of the input sequence (averaged), not the paper's
     100, for tractability.
  6. TOKEN RESAMPLING corruption is global (the whole short input sequence replaced by random different
     tokens of the same length), matching CPT's own `trace_corrupted` baseline -- not a local single-token
     subject corruption.

Architecture notes (Qwen3, from transformers/models/qwen3/modeling_qwen3.py):
  - RMSNorm(x) = x * (weight / rms(x)), no bias, no mean-centering -- its "linearization" used here is in
    fact an EXACT algebraic identity (not an approximation) when the real rms(x) is frozen from the actual
    forward: RMSNorm distributes exactly over any additive decomposition of x. The only error source is
    genuine floating-point rounding, checked via comp_err below.
  - MLP(x) = down_proj(silu(gate_proj(ln2(x))) * up_proj(ln2(x))) (SwiGLU, no biases). Freezing
    g = silu(gate_proj(ln2(x_real))) as a constant elementwise gate (exactly analogous to CPT's own frozen
    D_a = gelu(z)/z trick for GPT2's GELU MLP) makes down_proj(g * up_proj(ln2(C))) exactly linear in any
    additive component C of x, for the SAME reason: g and the RMSNorm scale are both frozen constants from
    the real forward, so mlp_view(.) distributes exactly over addition.
  - GQA + per-head q_norm/k_norm are internal to computing the attention WEIGHTS (the softmax gate), exactly
    analogous to CPT's own treatment of softmax as a frozen gate Dα -- they do not need separate unfolding
    since this pilot only decomposes the attention OUTPUT (post-softmax, pre-o_proj), not per-head.
"""
import copy
import math
import random

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
REAL_PREFIX = "בעקבות פסק דין ג'בארין זוכו ארבעה יהודים מהימין"
CORRECT_CONT_TOK = " שהוא"
ERROR_CONT_TOK = " והוא"

NUM_RESAMPLES = 5
MAX_SUBSET_SIZE = 3
RAND_SEED = 0

TERM_NAMES = ["residual", "attn", "mlp", "attn+mlp"]


def rms_scale(x, weight, eps):
    """Exact per-position RMSNorm scale vector: RMSNorm(x) = x * rms_scale(x, weight, eps)."""
    x32 = x.float()
    variance = x32.pow(2).mean(-1, keepdim=True)
    scale = weight.float() * torch.rsqrt(variance + eps)
    return scale  # broadcastable [*, hidden]


@torch.no_grad()
def decompose_forward(model, input_ids, device):
    """Runs the model layer-by-layer, computing at every block the EXACT additive decomposition
    zob = term_residual + term_attn + term_mlp + term_attn_mlp (coarse, 4 nodes/block, see module docstring).
    Returns: final logits, list of dict(term_name -> tensor[1, seq, hidden]) per block (28 dicts),
    list of per-block real hidden states (block outputs), and max |comp_err| observed (sanity check).
    """
    m = model.model
    hidden_states = m.embed_tokens(input_ids)
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos, sin = m.rotary_emb(hidden_states, position_ids)

    causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=hidden_states.dtype)
    causal_mask = torch.triu(causal_mask, diagonal=1).unsqueeze(0).unsqueeze(0)

    per_block_terms = []
    per_block_hidden = []
    max_comp_err = 0.0

    for layer in m.layers:
        residual_in = hidden_states

        ln1_out = layer.input_layernorm(hidden_states)
        attn_output, _ = layer.self_attn(
            hidden_states=ln1_out,
            attention_mask=causal_mask,
            position_ids=position_ids,
            past_key_values=None,
            use_cache=False,
            position_embeddings=(cos, sin),
        )
        zim = residual_in + attn_output  # real post-attention residual stream

        ln2 = layer.post_attention_layernorm
        scale2 = rms_scale(zim, ln2.weight, ln2.variance_epsilon)  # frozen real scale, shape [1,seq,hidden]
        ln2_out_real = (zim.float() * scale2).to(zim.dtype)
        gate_real = layer.mlp.act_fn(layer.mlp.gate_proj(ln2_out_real))  # frozen real SwiGLU gate
        mlp_out_real = layer.mlp.down_proj(gate_real * layer.mlp.up_proj(ln2_out_real))
        zob_real = zim + mlp_out_real  # real block output

        def mlp_view(component):
            ln2_c = (component.float() * scale2).to(zim.dtype)
            up_c = layer.mlp.up_proj(ln2_c)
            return layer.mlp.down_proj(gate_real * up_c)

        term_residual = residual_in
        term_attn = attn_output
        term_mlp = mlp_view(residual_in)
        term_attn_mlp = mlp_view(attn_output)

        divided = term_residual + term_attn + term_mlp + term_attn_mlp
        comp_err = (divided - zob_real).abs().max().item()
        max_comp_err = max(max_comp_err, comp_err)

        per_block_terms.append({
            "residual": term_residual, "attn": term_attn,
            "mlp": term_mlp, "attn+mlp": term_attn_mlp,
        })
        per_block_hidden.append(zob_real)
        hidden_states = zob_real

    final_hidden = m.norm(hidden_states)
    logits = model.lm_head(final_hidden)
    return logits, per_block_terms, per_block_hidden, max_comp_err


@torch.no_grad()
def continue_from_block(model, block_idx, modified_block_output, per_block_hidden, device, seq_len):
    """Re-runs blocks [block_idx+1 .. D-1] normally (real weights, no decomposition), starting from
    `modified_block_output` as block_idx's output, returning final logits."""
    m = model.model
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos, sin = m.rotary_emb(modified_block_output, position_ids)
    causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=modified_block_output.dtype)
    causal_mask = torch.triu(causal_mask, diagonal=1).unsqueeze(0).unsqueeze(0)

    hidden_states = modified_block_output
    for layer in m.layers[block_idx + 1:]:
        residual = hidden_states
        ln1_out = layer.input_layernorm(hidden_states)
        attn_output, _ = layer.self_attn(
            hidden_states=ln1_out, attention_mask=causal_mask, position_ids=position_ids,
            past_key_values=None, use_cache=False, position_embeddings=(cos, sin),
        )
        hidden_states = residual + attn_output
        residual2 = hidden_states
        ln2_out = layer.post_attention_layernorm(hidden_states)
        mlp_out = layer.mlp(ln2_out)
        hidden_states = residual2 + mlp_out

    final_hidden = m.norm(hidden_states)
    logits = model.lm_head(final_hidden)
    return logits


def decision(logits, correct_tok, error_tok, pos=-1):
    lc = logits[0, pos, correct_tok].item()
    le = logits[0, pos, error_tok].item()
    return ("correct" if lc > le else "error"), lc, le


def subsets_up_to(names, max_size):
    from itertools import combinations
    out = []
    for size in range(1, max_size + 1):
        out.extend(combinations(names, size))
    return out


@torch.no_grad()
def test_block(model, block_idx, real_terms_block, corrupted_terms_block_list, per_block_hidden,
                correct_tok, error_tok, device, seq_len, orig_decision):
    """Per-block Definition 7 search (necessity + sufficiency + minimality), capped at MAX_SUBSET_SIZE,
    over the 4 coarse nodes. Vhat corruption uses the mean of NUM_RESAMPLES corrupted-run term tensors."""
    corrupted_mean = {
        name: torch.stack([c[block_idx][name] for c in corrupted_terms_block_list], dim=0).mean(dim=0)
        for name in TERM_NAMES
    }

    def build(term_choice):
        # term_choice: dict name -> "real" or "corrupted"
        parts = []
        for name in TERM_NAMES:
            parts.append(real_terms_block[name] if term_choice[name] == "real" else corrupted_mean[name])
        return sum(parts)

    results = []
    found_minimal = []
    for subset in subsets_up_to(TERM_NAMES, MAX_SUBSET_SIZE):
        if any(set(f).issubset(set(subset)) for f in found_minimal):
            continue  # pruned: a strict subset is already a confirmed minimal causal set

        # necessity: V corrupted, Vhat (rest) real
        choice_nec = {name: ("corrupted" if name in subset else "real") for name in TERM_NAMES}
        out_nec = build(choice_nec)
        logits_nec = continue_from_block(model, block_idx, out_nec, per_block_hidden, device, seq_len)
        dec_nec, lc_n, le_n = decision(logits_nec, correct_tok, error_tok)
        necessity_satisfied = dec_nec != orig_decision

        # sufficiency: V real, Vhat (rest) corrupted
        choice_suf = {name: ("real" if name in subset else "corrupted") for name in TERM_NAMES}
        out_suf = build(choice_suf)
        logits_suf = continue_from_block(model, block_idx, out_suf, per_block_hidden, device, seq_len)
        dec_suf, lc_s, le_s = decision(logits_suf, correct_tok, error_tok)
        sufficiency_satisfied = dec_suf == orig_decision

        results.append({
            "subset": subset, "necessity": necessity_satisfied, "sufficiency": sufficiency_satisfied,
            "nec_margin": lc_n - le_n, "suf_margin": lc_s - le_s,
        })
        if necessity_satisfied and sufficiency_satisfied:
            found_minimal.append(subset)

    return results, found_minimal


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    random.seed(RAND_SEED)
    torch.manual_seed(RAND_SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device).eval()
    print("model loaded", flush=True)

    input_ids = tokenizer(REAL_PREFIX, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    print(f"context: {REAL_PREFIX!r} ({seq_len} tokens)", flush=True)

    correct_ids = tokenizer(CORRECT_CONT_TOK, add_special_tokens=False).input_ids
    error_ids = tokenizer(ERROR_CONT_TOK, add_special_tokens=False).input_ids
    shared = 0
    while shared < len(correct_ids) and shared < len(error_ids) and correct_ids[shared] == error_ids[shared]:
        shared += 1
    correct_tok, error_tok = correct_ids[shared], error_ids[shared]
    print(f"divergence tokens: correct={tokenizer.decode([correct_tok])!r} id={correct_tok}  "
          f"error={tokenizer.decode([error_tok])!r} id={error_tok}", flush=True)

    logits_real, real_terms, per_block_hidden, comp_err = decompose_forward(model, input_ids, device)
    dec, lc, le = decision(logits_real, correct_tok, error_tok)
    print(f"\n[SHORT-CONTEXT SANITY CHECK] decision={dec}  logit(correct)={lc:.3f}  logit(error)={le:.3f}  "
          f"margin={lc - le:+.3f}", flush=True)
    print(f"[CORRECTNESS CHECK] max |comp_err| across all 28 blocks (decomposition fidelity): {comp_err:.6e}",
          flush=True)
    orig_decision = dec

    corrupted_runs = []
    for i in range(NUM_RESAMPLES):
        rand_ids = torch.randint(low=0, high=tokenizer.vocab_size, size=(1, seq_len), device=device)
        _, c_terms, _, c_err = decompose_forward(model, rand_ids, device)
        corrupted_runs.append(c_terms)
        print(f"  corrupted resample {i}: comp_err={c_err:.6e}", flush=True)

    print("\n=== Per-block Definition 7 search (necessity+sufficiency+minimality), coarse 4-node, subset<=3 ===",
          flush=True)
    per_block_summary = []
    for j in range(len(real_terms)):
        results, minimal = test_block(model, j, real_terms[j], corrupted_runs, per_block_hidden,
                                        correct_tok, error_tok, device, seq_len, orig_decision)
        minimal_str = "; ".join("+".join(m) for m in minimal) if minimal else "(none found <=size3)"
        print(f"block {j:2d}: minimal causal node set(s): {minimal_str}", flush=True)
        per_block_summary.append({"block": j, "minimal": minimal, "all_results": results})

    print("\n=== Summary: which blocks have a minimal causal node set at all, and what kind ===", flush=True)
    for row in per_block_summary:
        if row["minimal"]:
            kinds = sorted(set(n for m in row["minimal"] for n in m))
            print(f"  block {row['block']:2d}: {kinds}")

    print("\n=== Hit-rate sanity check: prune EVERY block to ONLY its minimal causal node set "
          "(corrupt everything else), check final decision is still preserved ===", flush=True)
    corrupted_mean_per_block = [
        {name: torch.stack([c[j][name] for c in corrupted_runs], dim=0).mean(dim=0) for name in TERM_NAMES}
        for j in range(len(real_terms))
    ]
    hidden_states = model.model.embed_tokens(input_ids)
    m = model.model
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    for j, layer in enumerate(m.layers):
        keep = set(n for mset in per_block_summary[j]["minimal"] for n in mset)
        if not keep:
            # no minimal set found within cap -- conservatively keep everything real for this block
            hidden_states = per_block_hidden[j]
            continue
        parts = []
        for name in TERM_NAMES:
            if name in keep:
                # recompute this block's real term for the CURRENT (possibly already-modified) hidden_states
                pass
        # Since downstream blocks depend on upstream modifications, rebuild this block's terms from the
        # actual running hidden_states rather than the original cached real_terms.
        residual_in = hidden_states
        ln1_out = layer.input_layernorm(hidden_states)
        cos, sin = m.rotary_emb(hidden_states, position_ids)
        causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=hidden_states.dtype)
        causal_mask = torch.triu(causal_mask, diagonal=1).unsqueeze(0).unsqueeze(0)
        attn_output, _ = layer.self_attn(
            hidden_states=ln1_out, attention_mask=causal_mask, position_ids=position_ids,
            past_key_values=None, use_cache=False, position_embeddings=(cos, sin),
        )
        zim = residual_in + attn_output
        ln2 = layer.post_attention_layernorm
        scale2 = rms_scale(zim, ln2.weight, ln2.variance_epsilon)
        ln2_out_real = (zim.float() * scale2).to(zim.dtype)
        gate_real = layer.mlp.act_fn(layer.mlp.gate_proj(ln2_out_real))

        def mlp_view(component):
            ln2_c = (component.float() * scale2).to(zim.dtype)
            return layer.mlp.down_proj(gate_real * layer.mlp.up_proj(ln2_c))

        terms = {"residual": residual_in, "attn": attn_output,
                 "mlp": mlp_view(residual_in), "attn+mlp": mlp_view(attn_output)}
        corrupted = corrupted_mean_per_block[j]
        combined = sum(terms[name] if name in keep else corrupted[name] for name in TERM_NAMES)
        hidden_states = combined

    final_hidden = m.norm(hidden_states)
    logits_pruned = model.lm_head(final_hidden)
    dec_pruned, lc_p, le_p = decision(logits_pruned, correct_tok, error_tok)
    print(f"pruned-model decision: {dec_pruned}  (original: {orig_decision})  "
          f"logit(correct)={lc_p:.3f}  logit(error)={le_p:.3f}  margin={lc_p - le_p:+.3f}")
    print(f"HIT-RATE SANITY CHECK: {'PASS' if dec_pruned == orig_decision else 'FAIL'}")


if __name__ == "__main__":
    main()
