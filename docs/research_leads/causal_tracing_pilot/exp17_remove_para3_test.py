import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
FULL_TEXT = open("article_73088.txt", encoding="utf-8").read()
PARAGRAPHS = [p for p in FULL_TEXT.split("\n") if p.strip()]

PREFIX = "שרה כפרי נולדה ברוסיה,"
NEG_CONT = " עלתה לארץ ישראל"
POS_CONT = " עלו לארץ ישראל"

# condition A: paragraphs 0-7 (k=8), the full "group/uncle/brother" paragraph included
FULL_0_7 = PARAGRAPHS[0:8]
# condition B: same range, but paragraph index 3 (the uncle/group paragraph) REMOVED
WITHOUT_PARA3 = PARAGRAPHS[0:3] + PARAGRAPHS[4:8]

CANDIDATES = {
    "with_para3_group_uncle": "\n".join(FULL_0_7),
    "without_para3_group_uncle": "\n".join(WITHOUT_PARA3),
}

@torch.no_grad()
def continuation_logprob(model, tokenizer, premise, prefix, continuation, device):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full_prefix_text = prompt_text + " " + prefix
    prefix_ids = tokenizer(full_prefix_text, return_tensors="pt").input_ids.to(device)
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

    for name, premise in CANDIDATES.items():
        lp_neg = continuation_logprob(model, tokenizer, premise, PREFIX, NEG_CONT, device)
        lp_pos = continuation_logprob(model, tokenizer, premise, PREFIX, POS_CONT, device)
        diff = lp_neg - lp_pos
        winner = "FEM (correct)" if diff > 0 else "PLURAL (wrong)"
        print(f"{name:>28}:  fem={lp_neg:.3f}  pl={lp_pos:.3f}  diff={diff:+.3f}  -> {winner}")

if __name__ == "__main__":
    main()
