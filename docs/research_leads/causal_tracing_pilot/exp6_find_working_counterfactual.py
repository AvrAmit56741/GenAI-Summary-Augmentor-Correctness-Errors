"""
Before patching, we need a genuine minimal-pair counterfactual for case 27
that ACTUALLY flips the model's behavior toward the correct negated
continuation (Run B -- just correcting the earlier winner assertion --
did NOT do this, as already established). Test several candidate rephrasings
of the SOURCE's negation clause (keeping the downstream generated prefix
byte-identical) to find one that behaviorally works, before spending
patching budget on it.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREFIX_A = (
    "אלוף חמש פעמים, רוני אוסאליבן, ניצח במערכה האחרונה מול בארי הוקינס, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)

NEG_CONT = " שלא ניצח את אוסאליבן"
POS_CONT = " שניצח את אוסאליבן"

BASE_PREMISE_TAIL = (
    "עד למערכה המכרעת הזו בקרוסיבל, הוקינס, שנכנס למפגש האחרון כשהוא מוביל "
    "9-7, {neg_clause} את אוסאליבן ב-10 משחקים במשך 14 שנים. הניצחון היחיד שלו היה במפגש "
    "הראשון שלהם ב-2002."
)
PREMISE_HEAD = (
    "הפעלת מדיה אינה נתמכת במכשיר זה. רוני אוסאליבן, אלוף חמש פעמים, נראה בצרות קשות "
    "במצב של 12-9, אך הצליח להשיג רצפים של 124, 88 ו-63 כדי להשוות. בארי הוקינס, המדורג "
    "11 בעולם, פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אך לאחר שאוסאליבן נכנס לכדור "
    "בטעות, הוקינס השלים את הניצחון וישחק מול מרקו פו ברבע הגמר. הפעלת מדיה אינה נתמכת "
    "במכשיר זה. "
)

CANDIDATES = {
    "original": "לא ניצח",
    "emphatic_meolam": "מעולם לא ניצח",            # "never, not once, beaten"
    "emphatic_repeat": "לא ניצח, אף לא פעם אחת, לא ניצח",  # repeated negation
    "explicit_losses": "הפסיד ולא ניצח אפילו פעם אחת",  # "lost and did not win even once"
    "reworded_won_by": "ניצחונות ב-10 המפגשים הקודמים שייכים לאוסאליבן בלבד, ולא להוקינס, שלא ניצח",
}


def build_full_text(tokenizer, premise, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt_text + " " + prefix


@torch.no_grad()
def full_continuation_logprob(model, tokenizer, full_prefix_text, continuation, device):
    prefix_ids = tokenizer(full_prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)
    out = model(full_ids)
    logprobs = torch.log_softmax(out.logits[0], dim=-1)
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

    for name, neg_clause in CANDIDATES.items():
        premise = PREMISE_HEAD + BASE_PREMISE_TAIL.format(neg_clause=neg_clause)
        full_text = build_full_text(tokenizer, premise, PREFIX_A)
        lp_neg = full_continuation_logprob(model, tokenizer, full_text, NEG_CONT, device)
        lp_pos = full_continuation_logprob(model, tokenizer, full_text, POS_CONT, device)
        winner = "NEG (correct!)" if lp_neg > lp_pos else "POS (still wrong)"
        print(f"{name:>20}:  logprob NEG={lp_neg:.3f}  POS={lp_pos:.3f}  -> prefers {winner}")


if __name__ == "__main__":
    main()
