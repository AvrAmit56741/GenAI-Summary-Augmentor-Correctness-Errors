"""
Generalization test: does the "multi-entity-density biases toward plural"
mechanism (found in the Sarah Kafri case, exp16-exp19) reproduce on OTHER
real articles about a single female subject with dense family/group content
in the opening paragraphs? Tests Qwen3-8B on 4 new real Hebrew Wikipedia
biography articles (Linor Abargil, Aida Touma-Sliman, Olivia Wilde, Yael
Sharir) plus Sarah Kafri as the known positive control, all using the SAME
generic probe (a quote-attribution verb, naturally present in any biography)
so results are directly comparable across articles.
"""
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

with open("generalization_articles.json", encoding="utf-8") as f:
    NEW_ARTICLES = json.load(f)

KAFRI_PREMISE = open("article_73088.txt", encoding="utf-8").read()

ARTICLES = {
    "kafri_73088_CONTROL": (KAFRI_PREMISE, "שרה כפרי"),
    "abargil_225826": (NEW_ARTICLES["225826"], "לינור אברג'יל"),
    "touma_sliman_632907": (NEW_ARTICLES["632907"], "עאידה תומא סלימאן"),
    "wilde_880587": (NEW_ARTICLES["880587"], "אוליביה ויילד"),
    "sharir_1093499": (NEW_ARTICLES["1093499"], "יעל שרר"),
}

FEM_CONT = " סיפרה כי"
PL_CONT = " סיפרו כי"


def build_full_text(tokenizer, premise, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    return prompt_text + " " + prefix


@torch.no_grad()
def continuation_logprob(model, tokenizer, full_prefix_text, continuation, device):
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
    print(f"device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    print(f"{'article':>24}  {'logprob FEM':>11}  {'logprob PL':>10}  {'FEM-PL':>8}  result")
    for name, (premise, subj) in ARTICLES.items():
        prefix = f"{subj} בראיון מאוחר יותר"
        full_text = build_full_text(tokenizer, premise, prefix)
        lp_fem = continuation_logprob(model, tokenizer, full_text, FEM_CONT, device)
        lp_pl = continuation_logprob(model, tokenizer, full_text, PL_CONT, device)
        diff = lp_fem - lp_pl
        winner = "FEM (correct)" if diff > 0 else "PLURAL (wrong)"
        print(f"{name:>24}  {lp_fem:>11.3f}  {lp_pl:>10.3f}  {diff:>+8.3f}  {winner}")


if __name__ == "__main__":
    main()
