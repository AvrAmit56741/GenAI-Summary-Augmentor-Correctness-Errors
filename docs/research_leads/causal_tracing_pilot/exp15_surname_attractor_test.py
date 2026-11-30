import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
NEG_CONT = " עלתה לארץ ישראל"
POS_CONT = " עלו לארץ ישראל"

CANDIDATES = {
    "real_name_with_kafri": "שרה כפרי נולדה ברוסיה,",
    # replace the masculine-looking surname with an unambiguous female-only surname
    "unambiguous_surname": "שרה כהן נולדה ברוסיה,",
    # first name alone, no surname at all
    "first_name_only": "שרה נולדה ברוסיה,",
    # keep surname but DROP the first name (surname alone, to isolate its pull)
    "surname_alone": "כפרי נולדה ברוסיה,",
}

@torch.no_grad()
def continuation_logprob(model, tokenizer, prefix, continuation, device):
    prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids.to(device)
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
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    for name, prefix in CANDIDATES.items():
        lp_neg = continuation_logprob(model, tokenizer, prefix, NEG_CONT, device)
        lp_pos = continuation_logprob(model, tokenizer, prefix, POS_CONT, device)
        winner = "FEM SG (correct!)" if lp_neg > lp_pos else "PLURAL (wrong)"
        print(f"{name:>22}:  fem={lp_neg:.3f}  pl={lp_pos:.3f}  diff={lp_neg-lp_pos:+.3f}  -> {winner}")

if __name__ == "__main__":
    main()
