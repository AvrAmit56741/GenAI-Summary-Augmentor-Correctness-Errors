"""
CPT full-fidelity run (Causal Path Tracing, Jo et al. NeurIPS 2026) on DictaLM-3.0-1.7B-Instruct for
case 8 -- scaling exp48_cpt_case8_dictalm.py up along every axis that pilot scoped down for
tractability. The RMSNorm/SwiGLU/GQA architecture port itself is NOT re-derived here; it was verified
exact in exp48 (comp_err ~1.7e-2 absolute against hidden states up to ~1.3e4, HF-forward-matched to
1e-4) and is reused as-is, just applied per-head instead of coarse-4-node.

What changed vs exp48 (see exp48's own docstring for the parts that did NOT change):
  1. PER-HEAD GRANULARITY: n = 2H+2 = 34 path nodes/block (16 attn-head-only + 16 attn-head+MLP +
     1 residual-only + 1 MLP-only-from-residual), not the coarse 4-node version.
  2. FULL CROSS-BLOCK CAUSAL REFERENCING (the paper's Algorithm 2): blocks are processed BACKWARD,
     27 down to 0. Once block l's minimal causal node set(s) are found, `resolved_mask[l]` = the
     UNION of all minimal sets found for l (Algorithm 2 line 8's P). When testing any earlier block
     j < l, continuing the forward pass through block l no longer just replays l's real computation
     unconditionally -- it recomputes l's own decomposition from whatever hidden state is now
     flowing through (which may already be modified by the intervention at block j), then mixes:
     nodes in resolved_mask[l] keep their real (just-recomputed) value, everything else in l is
     replaced by l's corrupted-baseline term. If no minimal set was found for l within the subset
     budget (see #5), resolved_mask[l] = None and block l is conservatively left fully real
     (Algorithm 2's own fallback case when P is not confirmed to be a strict subset).
  3. FULL ARTICLE CONTEXT: uses exp35's complete PROMPT_TMPL(PREMISE) chat-wrapped instruction +
     REAL_PREFIX, i.e. the exact H1b context (not the short REAL_PREFIX-only context exp48 used).
     Tokenizes to 2073 tokens.
  4. 20 token-resamples (not exp48's 5, still short of the paper's 100) for the corrupted baseline.
  5. SUBSET-SIZE CAP <=3, same precedent as exp48/the paper's own IOI compromise -- but at n=34 this
     is no longer a token gesture (C(34,3)=5984 triples/block). To keep total wall-clock inside the
     "several hours" the coordinator approved rather than days, singles (34) and pairs (561) are
     tested EXHAUSTIVELY per block; if neither size yields a satisfying minimal set, UP TO
     TRIPLE_SAMPLE_BUDGET=150 RANDOMLY SAMPLED triples (not all 5984) are tried before giving up on
     that block. This sampling-under-budget is a new, additional deviation beyond the size cap
     itself, documented here rather than discovered silently in a multi-day runtime.
  6. PER-BLOCK WALL-CLOCK CAP (PER_BLOCK_TIME_BUDGET_SEC, new deviation found necessary only after
     calibration): each `continue_with_resolved` call's cost is dominated by how many LATER blocks
     must be recomputed, so it is near-zero when testing block 27 (0 remaining) but ~10-11s when
     testing block 0 (27 remaining) -- confirmed by direct measurement (block 27: ~0.001s/call,
     block 14, 13 remaining: ~6.7-10.6s/call). Algorithm 2 walks blocks 27->0, i.e. backward into
     INCREASING per-candidate cost, and each candidate subset costs 2 such calls (necessity +
     sufficiency). Exhaustive singles+pairs alone (595 candidates x 2) at the ~10s/call end would be
     ~3.3 hours for a SINGLE block, with up to 150 more triples on top -- far past the "several
     hours" budget once summed over the ~27 expensive low-index blocks. search_block() therefore
     stops issuing new candidate tests for a block once PER_BLOCK_TIME_BUDGET_SEC is exceeded,
     returning whatever minimal sets were already confirmed (possibly none, in which case the
     existing resolved_mask[j]=None fully-real fallback applies, same as an exhausted-budget
     no-result case). This bounds the whole 28-block backward sweep to <= 28 * 10min ~= 4.7h
     worst case; late (cheap) blocks finish on their own long before the cap and are unaffected.

Decision framing, intervention mechanism, and the exact RMSNorm/SwiGLU math are unchanged from exp48
-- see that file for the derivation. This file assumes it is correct and reuses it verbatim.
"""
import random
import time
from itertools import combinations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp35_connective_confusion_case8 import PROMPT_TMPL, PREMISE, REAL_PREFIX as H1B_REAL_PREFIX, build_prompt

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
CORRECT_CONT_TOK = " שהוא"
ERROR_CONT_TOK = " והוא"

NUM_HEADS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 128
N_REP = NUM_HEADS // NUM_KV_HEADS
NUM_LAYERS = 28

NUM_RESAMPLES = 20
MAX_SUBSET_SIZE = 3
TRIPLE_SAMPLE_BUDGET = 150
PER_BLOCK_TIME_BUDGET_SEC = 600
RAND_SEED = 0

TERM_NAMES = ["residual", "mlp"] + [f"attn_h{h}" for h in range(NUM_HEADS)] + \
             [f"attnmlp_h{h}" for h in range(NUM_HEADS)]


def rms_scale(x, weight, eps):
    x32 = x.float()
    variance = x32.pow(2).mean(-1, keepdim=True)
    return weight.float() * torch.rsqrt(variance + eps)


def build_causal_mask(seq_len, device, dtype):
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def decompose_block(layer, hidden_states, cos, sin, causal_mask):
    """Per-head additive decomposition of one Qwen3 decoder block. Returns (terms dict[34], real
    block output, comp_err). Exact up to floating point (see exp48's derivation notes)."""
    residual_in = hidden_states
    attn = layer.self_attn
    ln1_out = layer.input_layernorm(hidden_states)

    input_shape = ln1_out.shape[:-1]
    q = attn.q_norm(attn.q_proj(ln1_out).view(*input_shape, -1, HEAD_DIM)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(ln1_out).view(*input_shape, -1, HEAD_DIM)).transpose(1, 2)
    v = attn.v_proj(ln1_out).view(*input_shape, -1, HEAD_DIM).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k_rep = repeat_kv(k, N_REP)
    v_rep = repeat_kv(v, N_REP)

    attn_weights = torch.matmul(q, k_rep.transpose(2, 3)) * attn.scaling
    attn_weights = attn_weights + causal_mask
    attn_weights = torch.softmax(attn_weights.float(), dim=-1).to(q.dtype)
    head_wise = torch.matmul(attn_weights, v_rep)  # [B, 16, S, 128]
    head_wise_t = head_wise.transpose(1, 2).contiguous()  # [B, S, 16, 128]

    attn_output = attn.o_proj(head_wise_t.reshape(*input_shape, -1))
    zim = residual_in + attn_output

    ln2 = layer.post_attention_layernorm
    scale2 = rms_scale(zim, ln2.weight, ln2.variance_epsilon)
    ln2_out_real = (zim.float() * scale2).to(zim.dtype)
    gate_real = layer.mlp.act_fn(layer.mlp.gate_proj(ln2_out_real))
    mlp_out_real = layer.mlp.down_proj(gate_real * layer.mlp.up_proj(ln2_out_real))
    zob_real = zim + mlp_out_real

    def mlp_view(component):
        ln2_c = (component.float() * scale2).to(zim.dtype)
        return layer.mlp.down_proj(gate_real * layer.mlp.up_proj(ln2_c))

    o_w = attn.o_proj.weight  # [hidden, num_heads*head_dim], no bias
    terms = {"residual": residual_in, "mlp": mlp_view(residual_in)}
    attn_sum = torch.zeros_like(residual_in)
    attn_mlp_sum = torch.zeros_like(residual_in)
    for h in range(NUM_HEADS):
        w_h = o_w[:, h * HEAD_DIM:(h + 1) * HEAD_DIM]
        term_h = torch.nn.functional.linear(head_wise_t[:, :, h, :], w_h)
        terms[f"attn_h{h}"] = term_h
        attn_sum = attn_sum + term_h
        term_hm = mlp_view(term_h)
        terms[f"attnmlp_h{h}"] = term_hm
        attn_mlp_sum = attn_mlp_sum + term_hm

    divided = terms["residual"] + terms["mlp"] + attn_sum + attn_mlp_sum
    comp_err = (divided - zob_real).abs().max().item()
    return terms, zob_real, comp_err


@torch.no_grad()
def decompose_forward(model, input_ids, device, on_block=None, collect_terms=True):
    # on_block(j, terms), if given, is called right after block j's 34 terms are computed, so a
    # caller that only needs them folded into a running sum (the corrupted-resample loop) never
    # has to hold a second full 28-block decomposition in memory alongside this one -- with
    # collect_terms=False, per_block_terms stays empty and only the current block's terms are ever
    # alive at once (one resample's full decomposition is ~15.4GB fp32; one block's is ~550MB).
    m = model.model
    hidden_states = m.embed_tokens(input_ids)
    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0)
    cos, sin = m.rotary_emb(hidden_states, position_ids)
    causal_mask = build_causal_mask(seq_len, device, hidden_states.dtype)

    per_block_terms, per_block_hidden = [], []
    max_comp_err = 0.0
    for j, layer in enumerate(m.layers):
        terms, zob_real, comp_err = decompose_block(layer, hidden_states, cos, sin, causal_mask)
        max_comp_err = max(max_comp_err, comp_err)
        if on_block is not None:
            on_block(j, terms)
        if collect_terms:
            per_block_terms.append(terms)
        per_block_hidden.append(zob_real)
        hidden_states = zob_real
        del terms

    final_hidden = m.norm(hidden_states)
    logits = model.lm_head(final_hidden)
    return logits, per_block_terms, per_block_hidden, max_comp_err


def decision(logits, correct_tok, error_tok, pos=-1):
    lc = logits[0, pos, correct_tok].item()
    le = logits[0, pos, error_tok].item()
    return ("correct" if lc > le else "error"), lc, le


@torch.no_grad()
def continue_with_resolved(model, start_block_idx, hidden_states, resolved_mask, corrupted_mean_by_block,
                            device, seq_len):
    """Continues the forward pass through blocks [start_block_idx+1 .. NUM_LAYERS-1], applying each
    already-resolved block's causal-subpath-reference mask (Algorithm 2's P): nodes in the mask keep
    their real (freshly recomputed from the current, possibly-intervened hidden state) value; all
    other nodes in that block are replaced by its corrupted baseline. Blocks with no resolved mask
    (search found nothing within budget) are conservatively left fully real."""
    m = model.model
    cos, sin = m.rotary_emb(hidden_states, torch.arange(seq_len, device=device).unsqueeze(0))
    causal_mask = build_causal_mask(seq_len, device, hidden_states.dtype)

    for l in range(start_block_idx + 1, NUM_LAYERS):
        layer = m.layers[l]
        terms, zob_real, _ = decompose_block(layer, hidden_states, cos, sin, causal_mask)
        mask = resolved_mask.get(l)
        if mask is None:
            hidden_states = zob_real
        else:
            corrupted = corrupted_mean_by_block[l]
            hidden_states = sum(terms[name] if name in mask else corrupted[name] for name in TERM_NAMES)

    final_hidden = m.norm(hidden_states)
    return model.lm_head(final_hidden)


def candidate_subsets(names, max_size, triple_budget, rng):
    out = list(combinations(names, 1)) + list(combinations(names, 2))
    yield from out
    if max_size >= 3:
        all_triples_count = len(names) * (len(names) - 1) * (len(names) - 2) // 6
        if all_triples_count <= triple_budget:
            yield from combinations(names, 3)
        else:
            seen = set()
            attempts = 0
            while len(seen) < triple_budget and attempts < triple_budget * 5:
                attempts += 1
                trio = tuple(sorted(rng.sample(names, 3)))
                if trio not in seen:
                    seen.add(trio)
                    yield trio


@torch.no_grad()
def search_block(model, block_idx, real_terms_block, corrupted_terms_block, resolved_mask,
                  corrupted_mean_by_block, device, seq_len, orig_decision, correct_tok, error_tok, rng):
    found_minimal = []
    tested = 0
    t_start = time.monotonic()
    for subset in candidate_subsets(TERM_NAMES, MAX_SUBSET_SIZE, TRIPLE_SAMPLE_BUDGET, rng):
        if time.monotonic() - t_start > PER_BLOCK_TIME_BUDGET_SEC:
            break
        if any(set(f).issubset(set(subset)) for f in found_minimal):
            continue
        tested += 1

        out_nec = sum(corrupted_terms_block[n] if n in subset else real_terms_block[n] for n in TERM_NAMES)
        logits_nec = continue_with_resolved(model, block_idx, out_nec, resolved_mask, corrupted_mean_by_block,
                                             device, seq_len)
        dec_nec, _, _ = decision(logits_nec, correct_tok, error_tok)
        necessity_ok = dec_nec != orig_decision

        out_suf = sum(real_terms_block[n] if n in subset else corrupted_terms_block[n] for n in TERM_NAMES)
        logits_suf = continue_with_resolved(model, block_idx, out_suf, resolved_mask, corrupted_mean_by_block,
                                             device, seq_len)
        dec_suf, _, _ = decision(logits_suf, correct_tok, error_tok)
        sufficiency_ok = dec_suf == orig_decision

        if necessity_ok and sufficiency_ok:
            found_minimal.append(subset)
        if len(subset) == 2 and tested >= (NUM_HEADS * 2 + 2) + (NUM_HEADS * 2 + 2) * (NUM_HEADS * 2 + 1) // 2:
            pass  # exhausted all pairs; loop naturally proceeds to triples via the generator
    return found_minimal, tested


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    rng = random.Random(RAND_SEED)
    torch.manual_seed(RAND_SEED)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device).eval()
    print("model loaded", flush=True)

    prompt = build_prompt(tokenizer, PREMISE, enable_thinking=None)
    full_context = prompt + " " + H1B_REAL_PREFIX
    input_ids = tokenizer(full_context, return_tensors="pt").input_ids.to(device)
    seq_len = input_ids.shape[1]
    print(f"full H1b-matching context: {seq_len} tokens", flush=True)

    correct_ids = tokenizer(CORRECT_CONT_TOK, add_special_tokens=False).input_ids
    error_ids = tokenizer(ERROR_CONT_TOK, add_special_tokens=False).input_ids
    shared = 0
    while shared < len(correct_ids) and shared < len(error_ids) and correct_ids[shared] == error_ids[shared]:
        shared += 1
    correct_tok, error_tok = correct_ids[shared], error_ids[shared]
    print(f"divergence tokens: correct={tokenizer.decode([correct_tok])!r} id={correct_tok}  "
          f"error={tokenizer.decode([error_tok])!r} id={error_tok}", flush=True)

    logits_real, real_terms, per_block_hidden, comp_err = decompose_forward(model, input_ids, device)
    orig_decision, lc, le = decision(logits_real, correct_tok, error_tok)
    print(f"\n[FULL-CONTEXT DECISION] decision={orig_decision}  logit(correct)={lc:.3f}  "
          f"logit(error)={le:.3f}  margin={lc - le:+.3f}  (exp35 H1b reference: +0.29)", flush=True)
    print(f"[CORRECTNESS CHECK] max |comp_err| across all 28 blocks, per-head, real run: {comp_err:.6e}",
          flush=True)

    # NOTE: deliberately a running sum, not `corrupted_runs = [...]` + stack-and-mean at the end --
    # holding all NUM_RESAMPLES=20 full 28-block x 34-term decompositions of a 2073-token sequence
    # simultaneously (~15GB each, float32) peaks past 48GB and gets SIGKILL'd by the OS (confirmed:
    # exit 137 on this machine, dying after resample 1-2 of 20). A running sum only ever holds one
    # resample's decomposition plus one accumulator of the same size.
    corrupted_sum_by_block = [{name: None for name in TERM_NAMES} for _ in range(NUM_LAYERS)]

    def _fold_into_sum(j, terms):
        for name in TERM_NAMES:
            v = terms[name]
            corrupted_sum_by_block[j][name] = v if corrupted_sum_by_block[j][name] is None \
                else corrupted_sum_by_block[j][name] + v

    for i in range(NUM_RESAMPLES):
        rand_ids = torch.randint(low=0, high=tokenizer.vocab_size, size=(1, seq_len), device=device)
        _, _, _, c_err = decompose_forward(model, rand_ids, device, on_block=_fold_into_sum, collect_terms=False)
        print(f"  corrupted resample {i}: comp_err={c_err:.6e}", flush=True)

    corrupted_mean_by_block = [
        {name: corrupted_sum_by_block[j][name] / NUM_RESAMPLES for name in TERM_NAMES}
        for j in range(NUM_LAYERS)
    ]

    print(f"\n=== Algorithm 2: backward cross-block causal path tracing, per-head (n=34/block), "
          f"subset<=3 (pairs exhaustive, triples sampled up to {TRIPLE_SAMPLE_BUDGET}), "
          f"per-block time cap {PER_BLOCK_TIME_BUDGET_SEC}s ===", flush=True)
    resolved_mask = {}
    for j in reversed(range(NUM_LAYERS)):
        minimal_sets, tested = search_block(
            model, j, real_terms[j], corrupted_mean_by_block[j], resolved_mask,
            corrupted_mean_by_block, device, seq_len, orig_decision, correct_tok, error_tok, rng,
        )
        if minimal_sets:
            resolved_mask[j] = set().union(*[set(s) for s in minimal_sets])
            kinds = sorted(resolved_mask[j])
            print(f"block {j:2d}: {len(minimal_sets)} minimal set(s), union has {len(kinds)} node(s): "
                  f"{kinds}  (tested {tested} subsets)", flush=True)
        else:
            resolved_mask[j] = None
            print(f"block {j:2d}: no minimal set found within budget (tested {tested} subsets) -> "
                  f"fallback: block kept fully real", flush=True)

    print("\n=== Summary: resolved causal node sets per block (backward order) ===", flush=True)
    for j in range(NUM_LAYERS):
        mask = resolved_mask[j]
        if mask is None:
            print(f"  block {j:2d}: (fallback, fully real)")
        else:
            n_attn = sum(1 for n in mask if n.startswith("attn_h"))
            n_attnmlp = sum(1 for n in mask if n.startswith("attnmlp_h"))
            other = [n for n in mask if n in ("residual", "mlp")]
            print(f"  block {j:2d}: {other} + {n_attn} attn-head node(s) + {n_attnmlp} attn+mlp-head node(s)"
                  f"  -> {sorted(mask)}")

    print("\n=== Hit-rate sanity check: prune the WHOLE model to only every block's resolved causal "
          "node set (chained, Algorithm-2-consistent), check final decision preserved ===", flush=True)
    m = model.model
    hidden_states = m.embed_tokens(input_ids)
    cos, sin = m.rotary_emb(hidden_states, torch.arange(seq_len, device=device).unsqueeze(0))
    causal_mask = build_causal_mask(seq_len, device, hidden_states.dtype)
    for j, layer in enumerate(m.layers):
        terms, zob_real, _ = decompose_block(layer, hidden_states, cos, sin, causal_mask)
        mask = resolved_mask[j]
        if mask is None:
            hidden_states = zob_real
        else:
            corrupted = corrupted_mean_by_block[j]
            hidden_states = sum(terms[n] if n in mask else corrupted[n] for n in TERM_NAMES)
    final_hidden = m.norm(hidden_states)
    logits_pruned = model.lm_head(final_hidden)
    dec_pruned, lc_p, le_p = decision(logits_pruned, correct_tok, error_tok)
    print(f"pruned-model decision: {dec_pruned}  (original: {orig_decision})  "
          f"logit(correct)={lc_p:.3f}  logit(error)={le_p:.3f}  margin={lc_p - le_p:+.3f}")
    print(f"HIT-RATE SANITY CHECK: {'PASS' if dec_pruned == orig_decision else 'FAIL'}")


if __name__ == "__main__":
    main()
