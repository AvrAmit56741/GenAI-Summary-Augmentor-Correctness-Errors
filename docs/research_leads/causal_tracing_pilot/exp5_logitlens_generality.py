"""
Generality check: run the same logit-lens layer trace (Yu et al. style) on
two more cases:
  - CASE 64: a weaker/messier negation-drop (self-contradicts later in the
    same summary)
  - CASE 16 (CONTROL): the model CORRECTLY preserves negation here
    ("lo hefru" / did not violate). If the mechanism found for case 27
    (English-shaped middle layers, affirmative always ranked better) is a
    real, meaningful signature -- not a measurement artifact -- this control
    case should show the OPPOSITE qualitative pattern: the negated,
    correct continuation should win, at least by the final layers.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

CASES = {
    "64_weak_negation_drop": dict(
        premise=(
            "הצעותיה מהוות חלק ממבט רחב יותר על הכלכלה הדיגיטלית של בריטניה, בזמן שבו צרכנים "
            "וממשלות כאחד מכירים בכך שפס רחב הוא כמעט חיוני כמו אספקת מים וחשמל. כל עשר שנים, "
            "מפרסמת Ofcom את דעותיה על הכלכלה הדיגיטלית של בריטניה. המוקד היה האם היא תקרא "
            "לפירוק BT. החברה היא אחת מספקיות השירות הגדולות בבריטניה והיא גם בעלת Openreach, "
            "העסק האחראי על תשתיות הטלקום והפס הרחב. הרגולטור לא קרא לפירוק מבני מלא של BT "
            "ו-Openreach, אך המודל שהציע הוא, לפי האנליסט הטלקומי מת'יו האווט, \"שונה באופן "
            "משמעותי מזה שקיים היום\"."
        ),
        prefix=(
            "Ofcom, רגולטור הטלקום הבריטי, פרסמה סקירה על הכלכלה הדיגיטלית של בריטניה, "
            "בה הציעה מודל חדש ל-Openreach, חטיבת התשתיות של BT,"
        ),
        neg_continuation=" שלא כלל פירוק מבני מלא",   # "that did NOT include full structural separation" (correct per source)
        pos_continuation=" הכולל פירוק מבני מלא",       # "including full structural separation" (the model's actual error)
    ),
    "16_control_correct_negation": dict(
        premise=(
            "נאמר כי המטוסים הרוסיים טסו בקשת סביב צפון סקוטלנד מכיוון צפון-מזרח לפני שעברו "
            "מערבית לאירלנד. משרד ההגנה אמר שהם לא היו במרחב האווירי של בריטניה."
        ),
        prefix="מטוסים רוסיים טסו בקשת סביב צפון סקוטלנד, לפני שעברו ממערב לאירלנד,",
        neg_continuation=" ולא הפרו את מרחב האווירי של בריטניה",  # correct, and what the model actually did (via "mibli")
        pos_continuation=" והפרו את מרחב האווירי של בריטניה",      # hypothetical incorrect version
    ),
}


def build_full_text(tokenizer, premise, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt_text + " " + prefix


@torch.no_grad()
def logit_lens_trace(model, tokenizer, full_text, device, neg_cont, pos_cont):
    enc = tokenizer(full_text, return_tensors="pt").to(device)
    out = model(**enc, output_hidden_states=True)
    hidden_states = out.hidden_states
    final_ln = model.model.norm
    unembed = model.lm_head.weight

    neg_first_id = tokenizer.encode(neg_cont, add_special_tokens=False)[0]
    pos_first_id = tokenizer.encode(pos_cont, add_special_tokens=False)[0]
    neg_first_tok = tokenizer.decode([neg_first_id])
    pos_first_tok = tokenizer.decode([pos_first_id])

    results = []
    for layer_idx, h in enumerate(hidden_states):
        last_tok_h = h[0, -1, :]
        normed = final_ln(last_tok_h)
        logits = normed @ unembed.T
        rank_neg = (logits > logits[neg_first_id]).sum().item() + 1
        rank_pos = (logits > logits[pos_first_id]).sum().item() + 1
        top1_tok = tokenizer.decode([int(logits.argmax())])
        results.append((layer_idx, rank_neg, rank_pos, top1_tok))
    return results, neg_first_tok, pos_first_tok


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

    for case_name, case in CASES.items():
        full_text = build_full_text(tokenizer, case["premise"], case["prefix"])
        print(f"\n{'='*70}\nCASE: {case_name}\n{'='*70}")

        results, neg_tok, pos_tok = logit_lens_trace(
            model, tokenizer, full_text, device, case["neg_continuation"], case["pos_continuation"]
        )
        print(f"first token of NEG continuation: {neg_tok!r}")
        print(f"first token of POS continuation: {pos_tok!r}\n")
        print(f"{'layer':>5}  {'rank(NEG)':>10}  {'rank(POS)':>10}  top1 prediction")
        for layer_idx, rn, rp, top1 in results:
            marker = "  <-- NEG wins" if rn < rp else ""
            print(f"{layer_idx:>5}  {rn:>10}  {rp:>10}  {top1!r}{marker}")

        lp_neg = full_continuation_logprob(model, tokenizer, full_text, case["neg_continuation"], device)
        lp_pos = full_continuation_logprob(model, tokenizer, full_text, case["pos_continuation"], device)
        print(f"\nfull-sequence logprob NEG continuation: {lp_neg:.4f}")
        print(f"full-sequence logprob POS continuation: {lp_pos:.4f}")
        print(f"NEG preferred over POS: {lp_neg > lp_pos}")


if __name__ == "__main__":
    main()
