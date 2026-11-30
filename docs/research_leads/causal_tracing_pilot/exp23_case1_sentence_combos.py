"""
Follow-up to exp22: sentence 1 (O'Sullivan's comeback runs, 124/88/63) was
the single strongest contributor to case 1's negation-deletion error.
Tests combinations to see whether this resolves into a clean, mostly-
complete account like case 2's four paragraphs, or stays genuinely messy/
interacting (note some single removals in exp22 made things WORSE, unlike
case 2 where every relevant removal only ever helped).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

SENTENCES = [
    "הפעלת מדיה אינה נתמכת במכשיר זה.",
    "רוני אוסאליבן, אלוף חמש פעמים, נראה בצרות קשות במצב של 12-9, אך הצליח להשיג רצפים של 124, 88 ו-63 כדי להשוות.",
    "בארי הוקינס, המדורג 11 בעולם, פספס את ההזדמנות הראשונה שלו במערכה המכרעת.",
    "אך לאחר שאוסאליבן נכנס לכדור בטעות, הוקינס השלים את הניצחון וישחק מול מרקו פו ברבע הגמר.",
    "הפעלת מדיה אינה נתמכת במכשיר זה.",
    "עד למערכה המכרעת הזו בקרוסיבל, הוקינס, שנכנס למפגש האחרון כשהוא מוביל 9-7, לא ניצח את אוסאליבן ב-10 משחקים במשך 14 שנים.",
    "הניצחון היחיד שלו היה במפגש הראשון שלהם ב-2002.",
]
ALL_IDX = list(range(len(SENTENCES)))

PREFIX_A = (
    "אלוף חמש פעמים, רוני אוסאליבן, ניצח במערכה האחרונה מול בארי הוקינס, "
    "לאחר שהוקינס פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אוסאליבן השיג "
    "רצפים של 124, 88 ו-63 כדי להשוות. הוקינס,"
)
NEG_CONT = " שלא ניצח את אוסאליבן"
POS_CONT = " שניצח את אוסאליבן"

CONDITIONS = {
    "baseline_all": ALL_IDX,
    "without_1": [i for i in ALL_IDX if i not in (1,)],
    "without_1_2": [i for i in ALL_IDX if i not in (1, 2)],
    "without_1_4": [i for i in ALL_IDX if i not in (1, 4)],
    "without_1_2_4": [i for i in ALL_IDX if i not in (1, 2, 4)],
    "without_0_1_2_4": [i for i in ALL_IDX if i not in (0, 1, 2, 4)],
    "without_1_3": [i for i in ALL_IDX if i not in (1, 3)],
    "only_target_plus_6": [5, 6],
    "only_target_sentence": [5],
}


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

    print(f"{'condition':>20}  {'NEG':>8}  {'POS':>8}  {'diff':>8}  result")
    for name, idxs in CONDITIONS.items():
        premise = " ".join(SENTENCES[i] for i in idxs)
        lp_neg = continuation_logprob(model, tokenizer, build_full_text(tokenizer, premise, PREFIX_A), NEG_CONT, device)
        lp_pos = continuation_logprob(model, tokenizer, build_full_text(tokenizer, premise, PREFIX_A), POS_CONT, device)
        diff = lp_neg - lp_pos
        winner = "NEG (correct)" if diff > 0 else "POS (wrong)"
        print(f"{name:>20}  {lp_neg:>8.3f}  {lp_pos:>8.3f}  {diff:>+8.3f}  {winner}")


if __name__ == "__main__":
    main()
