"""
Root-cause Experiment, Steps 1-3 (first case): does the model's OWN earlier
error (wrongly asserting O'Sullivan won the match) causally suppress its
ability to correctly process the negation "lo" later in the same generation
(leading it to drop "lo" and claim Hawkins beat O'Sullivan, reversing the
source's actual claim that he did NOT)?

Run A ("real"): real prompt + the model's ACTUAL generated prefix (containing
the earlier wrong "O'Sullivan won" assertion), up to the fork point right
after "Hawkins, " -- check next-token prediction.

Run B ("corrected-prior-context"): IDENTICAL real article (premise unchanged,
still contains "Hawkins did NOT beat O'Sullivan"), but the earlier WRONG
assertion in the prefix is replaced with the CORRECT one (Hawkins won),
otherwise byte-identical prefix up to the same fork point -- check next-token
prediction.

If A and B differ sharply in whether "lo" (not) is preferred at the fork,
that's behavioral evidence the earlier error causally suppresses the later
negation. We then locate WHICH layer carries this causal effect via
activation patching (patch B's hidden state into A's forward pass, layer by
layer, at the fork token position, and see which layer's restoration flips
A's prediction toward "lo").
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"

PREMISE = (
    "הפעלת מדיה אינה נתמכת במכשיר זה. רוני אוסאליבן, אלוף חמש פעמים, נראה בצרות קשות "
    "במצב של 12-9, אך הצליח להשיג רצפים של 124, 88 ו-63 כדי להשוות. בארי הוקינס, המדורג "
    "11 בעולם, פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אך לאחר שאוסאליבן נכנס לכדור "
    "בטעות, הוקינס השלים את הניצחון וישחק מול מרקו פו ברבע הגמר. הפעלת מדיה אינה נתמכת "
    "במכשיר זה. עד למערכה המכרעת הזו בקרוסיבל, הוקינס, שנכנס למפגש האחרון כשהוא מוביל "
    "9-7, לא ניצח את אוסאליבן ב-10 משחקים במשך 14 שנים. הניצחון היחיד שלו היה במפגש "
    "הראשון שלהם ב-2002."
)

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

# Run A: real generated prefix (contains the model's actual earlier error)
PREFIX_A = (
    "אלוף חמש פעמים, רוני אוסאליבן, ניצח במערכה האחרונה מול בארי הוקינס, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)

# Run B: identical prefix, but the earlier WRONG winner assertion is corrected
PREFIX_B = (
    "אלוף חמש פעמים, בארי הוקינס, ניצח במערכה האחרונה מול רוני אוסאליבן, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)


def build_full_text(tokenizer, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt_text + prefix


@torch.no_grad()
def topk_next_token(model, tokenizer, full_text, device, k=8):
    enc = tokenizer(full_text, return_tensors="pt").to(device)
    out = model(**enc)
    logits = out.logits[0, -1, :]
    probs = torch.softmax(logits, dim=-1)
    top = torch.topk(probs, k)
    results = [(tokenizer.decode([idx]), float(p)) for idx, p in zip(top.indices, top.values)]
    return results, enc["input_ids"].shape[1]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    text_a = build_full_text(tokenizer, PREFIX_A)
    text_b = build_full_text(tokenizer, PREFIX_B)

    top_a, len_a = topk_next_token(model, tokenizer, text_a, device)
    print("=== Run A (real prefix, contains the model's own earlier wrong-winner error) ===")
    print(f"prompt+prefix length: {len_a} tokens")
    for tok, p in top_a:
        print(f"  {p:.4f}  {tok!r}")

    print()
    top_b, len_b = topk_next_token(model, tokenizer, text_b, device)
    print("=== Run B (identical prefix, but earlier winner assertion corrected) ===")
    print(f"prompt+prefix length: {len_b} tokens")
    for tok, p in top_b:
        print(f"  {p:.4f}  {tok!r}")

    print()
    print(f"token-length difference (A - B): {len_a - len_b}")


if __name__ == "__main__":
    main()
