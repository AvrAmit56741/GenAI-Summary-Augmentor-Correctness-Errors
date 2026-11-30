"""
Case 1 (DictaLM-3.0, negation-deletion, line 27) never got the same
content-level isolation treatment as case 2 -- it stopped at "no single
layer responsible" (the severing test). This closes that gap using the
exact same method as exp17-exp19 (paragraph removal for case 2), adapted
to sentence-level removal since case 1's source premise is a short 6/7-
sentence news blurb, not a long multi-paragraph biography.

CORRUPTED (error) condition throughout: the model's own REAL generated
prefix (which already contains its earlier, separate error -- wrongly
asserting O'Sullivan won the deciding frame), tested against the premise
with each sentence removed one at a time.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

SENTENCES = [
    "הפעלת מדיה אינה נתמכת במכשיר זה.",                                                   # 0: boilerplate
    "רוני אוסאליבן, אלוף חמש פעמים, נראה בצרות קשות במצב של 12-9, אך הצליח להשיג רצפים של 124, 88 ו-63 כדי להשוות.",  # 1: O'Sullivan's comeback runs
    "בארי הוקינס, המדורג 11 בעולם, פספס את ההזדמנות הראשונה שלו במערכה המכרעת.",            # 2: Hawkins missed first chance
    "אך לאחר שאוסאליבן נכנס לכדור בטעות, הוקינס השלים את הניצחון וישחק מול מרקו פו ברבע הגמר.",  # 3: Hawkins WON this match (contradicts model's own earlier error!)
    "הפעלת מדיה אינה נתמכת במכשיר זה.",                                                   # 4: boilerplate (duplicate)
    "עד למערכה המכרעת הזו בקרוסיבל, הוקינס, שנכנס למפגש האחרון כשהוא מוביל 9-7, לא ניצח את אוסאליבן ב-10 משחקים במשך 14 שנים.",  # 5: TARGET sentence (contains the negation) -- always kept
    "הניצחון היחיד שלו היה במפגש הראשון שלהם ב-2002.",                                      # 6: his only historical win
]
TARGET_IDX = 5

PREFIX_A = (
    "אלוף חמש פעמים, רוני אוסאליבן, ניצח במערכה האחרונה מול בארי הוקינס, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)
NEG_CONT = " שלא ניצח את אוסאליבן"   # correct (matches source sentence 5's negation)
POS_CONT = " שניצח את אוסאליבן"      # the model's actual error


def build_full_text(tokenizer, premise, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt_text + prefix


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
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    conditions = {"full_premise_baseline": list(range(len(SENTENCES)))}
    for i in range(len(SENTENCES)):
        if i == TARGET_IDX:
            continue
        conditions[f"without_sentence_{i}"] = [j for j in range(len(SENTENCES)) if j != i]

    print(f"{'condition':>24}  {'logprob NEG':>11}  {'logprob POS':>11}  {'NEG-POS':>8}  result")
    base_diff = None
    for name, idxs in conditions.items():
        premise = " ".join(SENTENCES[i] for i in idxs)
        lp_neg = continuation_logprob(model, tokenizer, build_full_text(tokenizer, premise, PREFIX_A), NEG_CONT, device)
        lp_pos = continuation_logprob(model, tokenizer, build_full_text(tokenizer, premise, PREFIX_A), POS_CONT, device)
        diff = lp_neg - lp_pos
        if name == "full_premise_baseline":
            base_diff = diff
        shift = "" if base_diff is None or name == "full_premise_baseline" else f"  (shift {diff-base_diff:+.3f})"
        winner = "NEG (correct)" if diff > 0 else "POS (wrong)"
        print(f"{name:>24}  {lp_neg:>11.3f}  {lp_pos:>11.3f}  {diff:>+8.3f}  {winner}{shift}")


if __name__ == "__main__":
    main()
