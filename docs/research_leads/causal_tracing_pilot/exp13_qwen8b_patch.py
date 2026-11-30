"""
Activation patching for Qwen3-8B's number/gender agreement error.
CORRUPTED (error): original prefix -> model prefers plural "alu" over the
  correct feminine-singular "alta".
CLEAN (working): same subject, with an explicit singular-woman disambiguator
  added -> model correctly prefers "alta".
Patch CLEAN's hidden state (last token of prefix) into CORRUPTED's forward
pass, one layer at a time (36 layers + embedding = 37 positions).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
PREMISE = open("article_73088.txt", encoding="utf-8").read()

PREFIX_CORRUPTED = (
    "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה "
    "במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה,"
)
PREFIX_CLEAN = (
    "שרה כפרי, כאישה יחידה, הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, "
    "פעילה במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה, ולבדה"
)

NEG_CONT = " עלתה לארץ ישראל"   # correct, feminine singular
POS_CONT = " עלו לארץ ישראל"     # the model's actual error, plural


def build_full_text(tokenizer, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    return prompt_text + " " + prefix


@torch.no_grad()
def capture_clean_states(model, tokenizer, prefix_text, device):
    enc = tokenizer(prefix_text, return_tensors="pt").to(device)
    out = model(**enc, output_hidden_states=True)
    last_tok_states = [h[0, -1, :].clone() for h in out.hidden_states]
    return last_tok_states


class PatchHook:
    def __init__(self, position, clean_vec):
        self.position = position
        self.clean_vec = clean_vec

    def __call__(self, module, inputs, output):
        if isinstance(output, tuple):
            hs = output[0]
            hs[0, self.position, :] = self.clean_vec
            return (hs,) + output[1:]
        else:
            output[0, self.position, :] = self.clean_vec
            return output


@torch.no_grad()
def continuation_logprob_with_patch(model, tokenizer, corrupted_prefix_text, continuation,
                                     device, patch_layer, clean_vec, patch_position):
    prefix_ids = tokenizer(corrupted_prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)

    handle = None
    if patch_layer is not None:
        if patch_layer == 0:
            target_module = model.model.embed_tokens
        else:
            target_module = model.model.layers[patch_layer - 1]
        hook = PatchHook(patch_position, clean_vec)
        handle = target_module.register_forward_hook(hook)

    try:
        out = model(full_ids)
    finally:
        if handle is not None:
            handle.remove()

    logprobs = torch.log_softmax(out.logits[0].float(), dim=-1)
    start = prefix_ids.shape[1]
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

    clean_text = build_full_text(tokenizer, PREFIX_CLEAN)
    corrupted_text = build_full_text(tokenizer, PREFIX_CORRUPTED)

    clean_states = capture_clean_states(model, tokenizer, clean_text, device)
    corrupted_len = tokenizer(corrupted_text, return_tensors="pt").input_ids.shape[1]
    patch_position = corrupted_len - 1

    lp_neg_base = continuation_logprob_with_patch(model, tokenizer, corrupted_text, NEG_CONT,
                                                    device, None, None, patch_position)
    lp_pos_base = continuation_logprob_with_patch(model, tokenizer, corrupted_text, POS_CONT,
                                                    device, None, None, patch_position)
    print(f"BASELINE (no patch): logprob SG={lp_neg_base:.3f}  PL={lp_pos_base:.3f}  "
          f"diff(SG-PL)={lp_neg_base - lp_pos_base:.3f}\n")

    n_layers = len(clean_states)
    print(f"{'patch_layer':>12}  {'logprob SG':>11}  {'logprob PL':>11}  {'SG-PL':>8}  {'shift vs base':>14}")
    for layer_idx in range(n_layers):
        clean_vec = clean_states[layer_idx]
        lp_neg = continuation_logprob_with_patch(model, tokenizer, corrupted_text, NEG_CONT,
                                                   device, layer_idx, clean_vec, patch_position)
        lp_pos = continuation_logprob_with_patch(model, tokenizer, corrupted_text, POS_CONT,
                                                   device, layer_idx, clean_vec, patch_position)
        diff = lp_neg - lp_pos
        shift = diff - (lp_neg_base - lp_pos_base)
        marker = "  <-- SG now preferred!" if diff > 0 else ""
        print(f"{layer_idx:>12}  {lp_neg:>11.3f}  {lp_pos:>11.3f}  {diff:>8.3f}  {shift:>14.3f}{marker}")


if __name__ == "__main__":
    main()
