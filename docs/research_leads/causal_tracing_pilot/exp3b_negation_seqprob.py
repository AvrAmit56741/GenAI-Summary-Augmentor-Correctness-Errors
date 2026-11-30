"""
Cleaner version of the behavioral test: instead of comparing single
next-token probabilities (confounded by the shared bare "sh" token),
directly teacher-force BOTH complete candidate phrasings -- "shlo nitzach"
(negated, correct per source) vs "shenitzach" (non-negated, the model's
actual error) -- and compare their total joint log-probabilities under
Run A (real, wrong-winner prefix) vs Run B (corrected-winner prefix).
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

PREFIX_A = (
    "אלוף חמש פעמים, רוני אוסאליבן, ניצח במערכה האחרונה מול בארי הוקינס, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)
PREFIX_B = (
    "אלוף חמש פעמים, בארי הוקינס, ניצח במערכה האחרונה מול רוני אוסאליבן, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)

CONTINUATION_NEG = " שלא ניצח את אוסאליבן"       # "who did NOT beat O'Sullivan" (correct per source)
CONTINUATION_POS = " שניצח את אוסאליבן"          # "who beat O'Sullivan" (the model's actual error)


def build_full_text(tokenizer, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt_text + prefix


@torch.no_grad()
def continuation_logprob(model, tokenizer, full_prefix_text, continuation, device):
    prefix_ids = tokenizer(full_prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)
    out = model(full_ids)
    logits = out.logits[0]  # (seq_len, vocab)
    logprobs = torch.log_softmax(logits, dim=-1)
    start = prefix_ids.shape[1]
    total_lp = 0.0
    per_token = []
    for i in range(cont_ids.shape[1]):
        tok_id = cont_ids[0, i].item()
        lp = logprobs[start - 1 + i, tok_id].item()
        total_lp += lp
        per_token.append((tokenizer.decode([tok_id]), lp))
    return total_lp, per_token


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    for run_name, prefix in [("A (real, wrong-winner context)", PREFIX_A),
                              ("B (corrected-winner context)", PREFIX_B)]:
        full_prefix_text = build_full_text(tokenizer, prefix)
        print(f"=== Run {run_name} ===")
        for label, cont in [("NEGATED  (correct per source)", CONTINUATION_NEG),
                             ("POSITIVE (the model's error)", CONTINUATION_POS)]:
            lp, per_tok = continuation_logprob(model, tokenizer, full_prefix_text, cont, device)
            print(f"  {label}: total logprob = {lp:.4f}  (prob = {2.718281828**lp:.6f})")
            print(f"    per-token: {per_tok}")
        print()


if __name__ == "__main__":
    main()
