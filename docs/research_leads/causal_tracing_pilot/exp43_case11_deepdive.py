"""
Case 11 deep-dive: directional_preposition_swap (מהעיר -> לעיר, Qwen3.8-Flash). Follow-up to
exp42, which found a clean negative on both proxies (no bias toward the error at any stage). This
script tests the two concrete leads raised in ../README.md's case-11 writeup instead of leaving
them as untested speculation:

  (A) Tokenizer re-check, IN REAL CONTEXT (not in isolation). `cross_model_root_cause/README.md`
      (section 2a-verify-causal) already logged this exact finding as "ל/עיר -- isolated" --
      i.e. counter-evidence against a tokenizer-fragmentation story -- but that check used the bare
      word with no leading space. Real running text always has a space before it (it follows the
      verb "להיגרע"). This re-checks with the correct leading space, on both of this project's
      standard proxies (which share the Qwen2-family tokenizer, per case 6's finding).

  (B) The "entangled with a bigger rewrite" hypothesis. Qwen3.8-Flash's real erroneous sentence
      didn't just flip מ/ל in place -- it also inserted the word "בעתיד" ("in the future") between
      the verb and the preposition: "...להיגרע **בעתיד** לעיר..." (vs. the source's "...להיגרע
      מהעיר..." with no such insertion). This tests whether conditioning on that extra word shifts
      either proxy's preference at the fork, which exp42 never tested (exp42's prefix ended at the
      bare verb "להיגרע", not "להיגרע בעתיד").
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REAL_PREFIX_BARE = "על פי \"תוכנית המאה\" היא עתידה, אי מתי, להיגרע"
REAL_PREFIX_WITH_BEATID = "על פי \"תוכנית המאה\" היא עתידה, אי מתי, להיגרע בעתיד"  # matches Qwen3.8-Flash's real insertion

CORRECT_CONT_TOK = " מהעיר"
ERROR_CONT_TOK = " לעיר"

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}


def part_a_tokenization(tokenizer):
    print("--- (A) tokenizer re-check: bare word vs. real in-context (leading space) ---")
    for w in ["לעיר", " לעיר", "מהעיר", " מהעיר", "להיגרע לעיר", "להיגרע מהעיר"]:
        ids = tokenizer(w, add_special_tokens=False).input_ids
        pieces = [tokenizer.decode([i]) for i in ids]
        print(f"  {w!r:20} -> {ids}  {pieces}")
    print()


@torch.no_grad()
def continuation_logprob(model, tokenizer, prefix_text, continuation, device):
    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)
    out = model(full_ids)
    logprobs = torch.log_softmax(out.logits[0].float(), dim=-1)
    start = prefix_ids.shape[1]
    total = 0.0
    for i in range(cont_ids.shape[1]):
        tok_id = cont_ids[0, i].item()
        total += logprobs[start - 1 + i, tok_id].item()
    return total


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)

    for model_name, (model_id, dtype) in MODELS.items():
        print(f"{'='*78}\nMODEL: {model_name}\n{'='*78}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        part_a_tokenization(tokenizer)

        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        model.to(device)
        model.eval()
        print("model loaded\n", flush=True)

        print("--- (B) does conditioning on the real 'בעתיד' insertion shift the fork? ---")
        lp_c_bare = continuation_logprob(model, tokenizer, REAL_PREFIX_BARE, CORRECT_CONT_TOK, device)
        lp_e_bare = continuation_logprob(model, tokenizer, REAL_PREFIX_BARE, ERROR_CONT_TOK, device)
        print(f"  prefix ending '...להיגרע' (exp42's original, no insertion):")
        print(f"    correct=' מהעיר' logprob={lp_c_bare:.3f}  error=' לעיר' logprob={lp_e_bare:.3f}  "
              f"diff={lp_c_bare - lp_e_bare:+.3f}")

        lp_c_beatid = continuation_logprob(model, tokenizer, REAL_PREFIX_WITH_BEATID, CORRECT_CONT_TOK, device)
        lp_e_beatid = continuation_logprob(model, tokenizer, REAL_PREFIX_WITH_BEATID, ERROR_CONT_TOK, device)
        print(f"  prefix ending '...להיגרע בעתיד' (matches Qwen3.8-Flash's real insertion):")
        print(f"    correct=' מהעיר' logprob={lp_c_beatid:.3f}  error=' לעיר' logprob={lp_e_beatid:.3f}  "
              f"diff={lp_c_beatid - lp_e_beatid:+.3f}")

        shift = (lp_c_beatid - lp_e_beatid) - (lp_c_bare - lp_e_bare)
        print(f"  SHIFT caused by inserting 'בעתיד': {shift:+.3f} "
              f"({'moves toward error' if shift < 0 else 'moves toward correct, or no real effect'})\n")

        del model


if __name__ == "__main__":
    main()
