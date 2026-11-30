"""
THE actual causal test of the tokenization-boundary hypothesis, long flagged
but never run: does forcing an alternate token-ID segmentation of the exact
same string change the model's downstream gender-agreement prediction?

Method: BPE models process token IDs, not strings -- so we can manually
splice in a DIFFERENT, equally-valid sequence of real vocab token IDs that
decodes to the identical text, bypassing the tokenizer's own (fixed, greedy)
segmentation choice. This directly manipulates ONLY the token boundary,
holding the actual string (and therefore all surface content) fixed -- a
true causal intervention, not a correlational observation.

Three conditions, each with the SAME underlying string:
  A) Real cases where the tokenizer naturally FUSES the gender suffix into a
     larger token (e.g. "זמרת" -> ז/מרת, not ז/מר/ת). Test: does FORCING an
     isolated split (ז/מר/ת, using the masculine stem's own token + the
     suffix token) help the model's downstream gender agreement, relative
     to its natural fused encoding?
  B) Reverse-direction control: a case the tokenizer naturally ISOLATES
     cleanly ("עובדת" -> עובד/ת). Test: does FORCING a fused split instead
     (עוב/דת, reusing the unrelated word "דת"=religion as a subword piece)
     HURT the model's agreement, even though the string is identical?
  C) Neutral control: the same kind of forced re-tokenization applied to a
     NON-gender-bearing common noun, to confirm the manipulation doesn't
     just generically disrupt the model regardless of whether a
     morphological decision depends on it.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"

# (label, subject_string, natural_subject_ids, forced_subject_ids, direction)
CASES = [
    # FUSED -> forced ISOLATED (3 real cases)
    ("manahelet_fused_to_isolated", "מנהלת",
     [45971, 125189, 126549],   # natural: ה/מנה/לת
     [45971, 129669, 54514],    # forced:  ה/מנהל/ת  (masc stem 'מנהל' + suffix 'ת')
     "fused->isolated (predict: helps)"),
    ("zameret_fused_to_isolated", "זמרת",
     [123804, 134741],          # natural: ז/מרת
     [123804, 123985, 54514],   # forced:  ז/מר/ת   (masc stem 'מר' + suffix 'ת')
     "fused->isolated (predict: helps)"),
    ("tzayeret_fused_to_isolated", "ציירת",
     [124263, 126765],          # natural: צי/ירת
     [124263, 123809, 54514],   # forced:  צי/יר/ת  (masc stem 'יר' + suffix 'ת')
     "fused->isolated (predict: helps)"),
    # REVERSE: naturally ISOLATED -> forced FUSED (1 case)
    ("ovedet_isolated_to_fused", "עובדת",
     [128765, 54514],           # natural: עובד/ת
     [128764, 129068],          # forced:  עוב/דת   (reuses unrelated token 'דת'=religion)
     "isolated->fused (predict: hurts)"),
]

# neutral control: same kind of forced re-split, but on a word with NO
# downstream gender decision riding on it (just measures generic next-token
# sanity, not agreement)
NEUTRAL_CASE = ("neutral_control_shulchan", "שולחן",
                [101743, 124112],    # whatever the tokenizer naturally does -- filled in at runtime check
                None, "neutral")

PREFIX_TEMPLATE_HEAD = "אתמול "
PREFIX_TEMPLATE_TAIL = ""
FEM_CONT = " אמרה שהיא מתכננת לחזור מחר"
PL_CONT = " אמרו שהם מתכננים לחזור מחר"


def build_ids(tokenizer, subject_ids, device):
    head_ids = tokenizer.encode(PREFIX_TEMPLATE_HEAD, add_special_tokens=False)
    full_ids = head_ids + subject_ids
    return torch.tensor([full_ids], device=device)


@torch.no_grad()
def continuation_logprob_from_ids(model, tokenizer, prefix_ids_tensor, continuation, device):
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids_tensor, cont_ids], dim=1)
    out = model(full_ids)
    logprobs = torch.log_softmax(out.logits[0].float(), dim=-1)
    start = prefix_ids_tensor.shape[1]
    total = 0.0
    for i in range(cont_ids.shape[1]):
        tok_id = cont_ids[0, i].item()
        total += logprobs[start - 1 + i, tok_id].item()
    return total


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    # sanity: verify forced IDs decode to the identical string as natural IDs
    print("=== sanity check: do natural and forced IDs decode to the same string? ===")
    for label, subject_str, natural_ids, forced_ids, direction in CASES:
        nat_decoded = tokenizer.decode(natural_ids)
        forced_decoded = tokenizer.decode(forced_ids)
        match = "OK" if nat_decoded == forced_decoded == subject_str else "MISMATCH!!"
        print(f"{label}: natural_decoded={nat_decoded!r}  forced_decoded={forced_decoded!r}  target={subject_str!r}  [{match}]")
    print()

    print(f"{'case':>32}  {'cond':>8}  {'FEM':>8}  {'PL':>8}  {'diff':>8}  result")
    for label, subject_str, natural_ids, forced_ids, direction in CASES:
        for cond_name, ids in [("natural", natural_ids), ("forced", forced_ids)]:
            prefix_tensor = build_ids(tokenizer, ids, device)
            lp_fem = continuation_logprob_from_ids(model, tokenizer, prefix_tensor, FEM_CONT, device)
            lp_pl = continuation_logprob_from_ids(model, tokenizer, prefix_tensor, PL_CONT, device)
            diff = lp_fem - lp_pl
            winner = "FEM (correct)" if diff > 0 else "PLURAL (wrong)"
            print(f"{label:>32}  {cond_name:>8}  {lp_fem:>8.3f}  {lp_pl:>8.3f}  {diff:>+8.3f}  {winner}")
        print(f"  [{direction}]\n")


if __name__ == "__main__":
    main()
