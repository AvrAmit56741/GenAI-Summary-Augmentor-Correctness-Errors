"""
Find a working minimal-pair counterfactual for Qwen3-8B's number-agreement
error, testing candidates that make the subject (Sarah Kafri, singular
female) more locally salient right before the verb -- testing the attractor/
long-distance-tracking hypothesis specifically (the subject is several
clauses back from the error site in the real generated prefix).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
PREMISE = open("article_73088.txt", encoding="utf-8").read()

NEG_CONT = " עלתה לארץ ישראל"   # correct, singular
POS_CONT = " עלו לארץ ישראל"     # the model's actual error, plural

CANDIDATES = {
    "original": "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה,",
    "subject_repeated": "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה במושבים, גננת ומייסדת כפר יהושע. שרה כפרי נולדה ברוסיה,",
    "subject_right_before": "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה, ושרה כפרי עצמה",
    "pronoun_she_inserted": "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה, והיא",
    "short_prefix": "שרה כפרי נולדה ברוסיה,",
}


def build_full_text(tokenizer, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    return prompt_text + " " + prefix


@torch.no_grad()
def full_continuation_logprob(model, tokenizer, full_prefix_text, continuation, device):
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

    for name, prefix in CANDIDATES.items():
        full_text = build_full_text(tokenizer, prefix)
        lp_neg = full_continuation_logprob(model, tokenizer, full_text, NEG_CONT, device)
        lp_pos = full_continuation_logprob(model, tokenizer, full_text, POS_CONT, device)
        winner = "SINGULAR (correct!)" if lp_neg > lp_pos else "PLURAL (still wrong)"
        print(f"{name:>22}:  logprob SG={lp_neg:.3f}  PL={lp_pos:.3f}  diff={lp_neg-lp_pos:+.3f}  -> {winner}")


if __name__ == "__main__":
    main()
