"""
Root-cause Experiment on Qwen3-8B's number-agreement error ("alu" plural
instead of "alta" singular, for the singular female subject Sarah Kafri).
Step 2: logit-lens layer trace at the real fork point to classify
enrichment-type vs extraction-type, same method as the negation case.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
PREMISE = open("article_73088.txt", encoding="utf-8").read()

# exact real generated prefix up to the fork point (reproduced verbatim,
# including the model's own Arabic-script artifact for "Russia")
PREFIX_A = (
    "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה "
    "במושבים, גננת ומייסדת כפר יהושע. נולדה בروسيה,"
)

NEG_TOKEN = " על"   # start of "עלתה" (correct, singular)
POS_TOKEN = " ע"    # start of "עלו" (the model's actual error, plural)


def build_full_text(tokenizer, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    return prompt_text + prefix


@torch.no_grad()
def logit_lens_trace(model, tokenizer, full_text, device, target_tokens):
    enc = tokenizer(full_text, return_tensors="pt").to(device)
    out = model(**enc, output_hidden_states=True)
    hidden_states = out.hidden_states
    final_ln = model.model.norm
    unembed = model.lm_head.weight

    target_ids = {t: tokenizer.encode(t, add_special_tokens=False)[0] for t in target_tokens}

    results = []
    for layer_idx, h in enumerate(hidden_states):
        last_tok_h = h[0, -1, :].float()
        normed = final_ln(last_tok_h.to(model.dtype))
        logits = (normed.float() @ unembed.float().T)
        ranks = {}
        for name, tid in target_ids.items():
            rank = (logits > logits[tid]).sum().item() + 1
            ranks[name] = rank
        top1_tok = tokenizer.decode([int(logits.argmax())])
        results.append((layer_idx, ranks, top1_tok))
    return results


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    full_text = build_full_text(tokenizer, PREFIX_A)
    results = logit_lens_trace(model, tokenizer, full_text, device, [NEG_TOKEN, POS_TOKEN])
    print(f"n_layers (incl. embedding): {len(results)}\n")
    print(f"{'layer':>5}  {'rank(עלתה)':>11}  {'rank(עלו)':>10}  top1 prediction")
    for layer_idx, ranks, top1 in results:
        marker = "  <-- correct wins" if ranks[NEG_TOKEN] < ranks[POS_TOKEN] else ""
        print(f"{layer_idx:>5}  {ranks[NEG_TOKEN]:>11}  {ranks[POS_TOKEN]:>10}  {top1!r}{marker}")


if __name__ == "__main__":
    main()
