import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
FULL_TEXT = open("article_73088.txt", encoding="utf-8").read()
PARAGRAPHS = [p for p in FULL_TEXT.split("\n") if p.strip()]
print(f"n paragraphs: {len(PARAGRAPHS)}")

PREFIX = "שרה כפרי נולדה ברוסיה,"
NEG_CONT = " עלתה לארץ ישראל"   # correct
POS_CONT = " עלו לארץ ישראל"     # error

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
    return total, prefix_ids.shape[1]

def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    print(f"{'k (paragraphs)':>15}  {'tokens':>7}  {'fem logprob':>12}  {'pl logprob':>11}  {'diff':>8}  winner")
    for k in range(1, len(PARAGRAPHS) + 1):
        truncated = "\n".join(PARAGRAPHS[:k])
        lp_neg, n_tok = continuation_logprob(model, tokenizer, truncated, PREFIX, NEG_CONT, device)
        lp_pos, _ = continuation_logprob(model, tokenizer, truncated, PREFIX, POS_CONT, device)
        diff = lp_neg - lp_pos
        winner = "FEM (correct)" if diff > 0 else "PLURAL (wrong)"
        marker = "  <-- has para4 (the fact itself)" if k == 5 else ""
        print(f"{k:>15}  {n_tok:>7}  {lp_neg:>12.3f}  {lp_pos:>11.3f}  {diff:>+8.3f}  {winner}{marker}")

if __name__ == "__main__":
    main()
