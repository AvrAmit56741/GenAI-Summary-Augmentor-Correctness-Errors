import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
PREMISE = open("article_73088.txt", encoding="utf-8").read()

CANDIDATES = {
    # test 1: does the plural bias persist WITHOUT the "la'aretz" idiom object?
    "no_idiom_object": ("שרה כפרי נולדה ברוסיה, ואחר כך", " עלתה לגור בתל אביב", " עלו לגור בתל אביב"),
    # test 2: explicit singular disambiguator right before the verb
    "explicit_single_woman": ("שרה כפרי, כאישה יחידה, נולדה ברוסיה, ולבדה", " עלתה לארץ ישראל", " עלו לארץ ישראל"),
    # test 3: same idiom, totally different (male) singular subject, to see if ANY singular subject gets "alu"
    "male_subject_control": ("דוד בן-גוריון נולד ברוסיה,", " עלה לארץ ישראל", " עלו לארץ ישראל"),
    # test 4: original, for reference
    "original": ("שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה,", " עלתה לארץ ישראל", " עלו לארץ ישראל"),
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
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    for name, (prefix, sg_cont, pl_cont) in CANDIDATES.items():
        full_text = build_full_text(tokenizer, prefix)
        lp_sg = full_continuation_logprob(model, tokenizer, full_text, sg_cont, device)
        lp_pl = full_continuation_logprob(model, tokenizer, full_text, pl_cont, device)
        winner = "SINGULAR (correct!)" if lp_sg > lp_pl else "PLURAL (wrong)"
        print(f"{name:>22}:  SG={lp_sg:.3f}  PL={lp_pl:.3f}  diff={lp_sg-lp_pl:+.3f}  -> {winner}")


if __name__ == "__main__":
    main()
