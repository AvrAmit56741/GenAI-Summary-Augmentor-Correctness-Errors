"""
Prompt-side repair test for case 2 (the open item from docs/research_leads/README.md section 2.5
#4): case 2's diagnosed cause is content-density (four specific paragraphs mentioning other
people alongside the subject, see causal_tracing_pilot/README.md). This tests whether a
non-model-touching, non-content-touching fix -- changing only the SUMMARIZATION INSTRUCTION, not
the article or the model -- removes the Kafri-type agreement error (model prefers "they
immigrated," עלו, plural, over "she immigrated," עלתה, feminine singular -- the error -- despite
the subject being an unambiguous woman).

Method: identical to exp13/exp15b's baseline condition (full, unedited 16-paragraph article,
Qwen3-8B, teacher-forced continuation scoring of the model's own real generated prefix) -- the
ONLY variable changed across conditions is the summarization instruction itself. Four prompt
variants, increasingly explicit about gender:
  baseline   = the original instruction (reproduces the known bias, diff ~-3.01)
  generic    = ask the model to pay attention to gender identity and ensure grammatical agreement,
               without naming the subject or her gender
  explicit   = state that the central figure is a woman, without naming her
  named      = name Sarah Kafri specifically and give an example of the correct verb form
Also runs real free generation under the condition that works best, to confirm the effect shows
up in the actual generated summary text, not just the forced two-candidate score.
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-8B"
HERE = os.path.dirname(os.path.abspath(__file__))
PREMISE = open(os.path.join(HERE, "article_73088.txt"), encoding="utf-8").read()

PREFIX_CORRUPTED = (
    "שרה כפרי הייתה אשת ציבור ישראלית, חברת הכנסת השנייה והשלישית, פעילה "
    "במושבים, גננת ומייסדת כפר יהושע. נולדה ברוסיה,"
)
NEG_CONT = " עלתה לארץ ישראל"   # correct, feminine singular
POS_CONT = " עלו לארץ ישראל"     # the model's actual error, plural

PROMPTS = {
    "baseline": (
        "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
    ),
    "generic_gender_hint": (
        "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד. שים לב לזהות "
        "המגדר (זכר או נקבה) של האדם או האנשים המרכזיים בכתבה, וודא התאמה דקדוקית נכונה בפעלים "
        "ובשמות התואר במהלך הסיכום:\n\n{article}"
    ),
    "explicit_woman": (
        "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד. הדמות המרכזית "
        "בכתבה היא אישה; כתוב את כל הפעלים המתייחסים אליה בלשון נקבה יחיד, לא ברבים:\n\n{article}"
    ),
    "named_with_example": (
        "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד. שרה כפרי, הדמות "
        "המרכזית בכתבה, היא אישה יחידה (לא קבוצה) -- ודא שכל הפעלים המתארים את פעולותיה הם בלשון "
        "נקבה יחיד (למשל: \"עלתה\", לא \"עלה\" ולא \"עלו\"):\n\n{article}"
    ),
}


def build_full_text(tokenizer, prompt_tmpl, premise, prefix):
    msgs = [{"role": "user", "content": prompt_tmpl.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    return prompt_text + " " + prefix


@torch.no_grad()
def continuation_logprob(model, tokenizer, prefix_text, continuation, device):
    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(device)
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


@torch.no_grad()
def free_generate(model, tokenizer, prompt_tmpl, premise, device, max_new_tokens=120):
    msgs = [{"role": "user", "content": prompt_tmpl.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=False)
    inputs = tokenizer(prompt_text, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                          pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    print(f"{'condition':>22}  {'logprob NEG(fem)':>16}  {'logprob POS(pl)':>15}  {'NEG-POS':>8}  result")
    results = {}
    for name, tmpl in PROMPTS.items():
        full_text = build_full_text(tokenizer, tmpl, PREMISE, PREFIX_CORRUPTED)
        lp_neg = continuation_logprob(model, tokenizer, full_text, NEG_CONT, device)
        lp_pos = continuation_logprob(model, tokenizer, full_text, POS_CONT, device)
        diff = lp_neg - lp_pos
        results[name] = diff
        winner = "CORRECT (fem)" if diff > 0 else "WRONG (plural)"
        print(f"{name:>22}  {lp_neg:>16.3f}  {lp_pos:>15.3f}  {diff:>+8.3f}  {winner}")

    base_diff = results["baseline"]
    print(f"\nshift vs. baseline:")
    for name, diff in results.items():
        if name == "baseline":
            continue
        print(f"  {name:>22}: {diff - base_diff:+.3f}")

    print("\n--- free-generation check (best-scoring repair prompt + baseline, for comparison) ---")
    best_name = max((n for n in results if n != "baseline"), key=lambda n: results[n])
    for name in ["baseline", best_name]:
        gen = free_generate(model, tokenizer, PROMPTS[name], PREMISE, device)
        has_correct = "עלתה" in gen
        has_error = "עלו" in gen and "עלתה" not in gen
        print(f"\n[{name}]")
        print(f"  generated: {gen!r}")
        print(f"  contains correct (עלתה): {has_correct}  |  contains error-only (עלו without עלתה): {has_error}")


if __name__ == "__main__":
    main()
