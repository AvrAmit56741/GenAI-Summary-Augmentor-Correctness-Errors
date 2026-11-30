import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
FULL_TEXT = open("article_73088.txt", encoding="utf-8").read()
PARAGRAPHS = [p for p in FULL_TEXT.split("\n") if p.strip()]

PREFIX = "שרה כפרי נולדה ברוסיה,"
NEG_CONT = " עלתה לארץ ישראל"
POS_CONT = " עלו לארץ ישראל"

BASE_RANGE = list(range(0, 8))  # paragraphs 0-7, matching exp17's scope
WITHOUT_3 = [i for i in BASE_RANGE if i != 3]

CONDITIONS = {
    "all_0-7_baseline": BASE_RANGE,
    "without_3_only": WITHOUT_3,  # already tested in exp17, re-included for a consistency check
}
# now additionally remove each OTHER paragraph (on top of removing 3) one at a time
for extra in [0, 1, 2, 5, 6, 7]:
    CONDITIONS[f"without_3_and_{extra}"] = [i for i in WITHOUT_3 if i != extra]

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

    baseline_diff = None
    for name, indices in CONDITIONS.items():
        premise = "\n".join(PARAGRAPHS[i] for i in indices)
        lp_neg = continuation_logprob(model, tokenizer, premise, PREFIX, NEG_CONT, device)
        lp_pos = continuation_logprob(model, tokenizer, premise, PREFIX, POS_CONT, device)
        diff = lp_neg - lp_pos
        if name == "all_0-7_baseline":
            baseline_diff = diff
        winner = "FEM (correct)" if diff > 0 else "PLURAL (wrong)"
        improvement = f"  (vs baseline: {diff - baseline_diff:+.3f})" if baseline_diff is not None and name != "all_0-7_baseline" else ""
        print(f"{name:>24}:  diff={diff:+.3f}  -> {winner}{improvement}")

if __name__ == "__main__":
    main()
