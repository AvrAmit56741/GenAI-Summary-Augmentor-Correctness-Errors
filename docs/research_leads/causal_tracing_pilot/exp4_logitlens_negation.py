"""
Root-cause Experiment, Step 2: logit-lens layer trace at the actual fork
point (Run A's real generation context, right after "Hawkins, ") to classify
the negation-deletion error as enrichment-type (the correct "shlo" token
never achieves a good rank at ANY layer -- the model never properly
retrieved/encoded the negation) vs extraction-type (it achieves a good rank
at some middle layer, then gets overridden by the final layer).

Method follows Yu, Cao, Cheung, Dong (2024) "Mechanistic Understanding and
Mitigation of Language Model Non-Factual Hallucinations": at each layer l,
apply the model's own final LayerNorm + unembedding matrix directly to that
layer's hidden state (the "logit lens"), and record the rank of the
candidate token in the resulting distribution. A good (low) rank at some
layer means the information was available internally even if not ultimately
output.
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

NEG_TOKEN = " שלא"   # correct, negated continuation (per source)
POS_TOKEN = " שנ"    # the model's actual (incorrect) continuation


def build_full_text(tokenizer, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=PREMISE)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt_text + prefix


@torch.no_grad()
def logit_lens_trace(model, tokenizer, full_text, device, target_tokens):
    enc = tokenizer(full_text, return_tensors="pt").to(device)
    out = model(**enc, output_hidden_states=True)
    hidden_states = out.hidden_states  # tuple of (n_layers+1) tensors, (1, seq, hidden)
    final_ln = model.model.norm  # DictaLM/Qwen3-style final layer norm
    unembed = model.lm_head.weight  # (vocab, hidden)

    target_ids = {t: tokenizer.encode(t, add_special_tokens=False)[0] for t in target_tokens}
    vocab_size = unembed.shape[0]

    results = []
    for layer_idx, h in enumerate(hidden_states):
        last_tok_h = h[0, -1, :]  # (hidden,)
        normed = final_ln(last_tok_h)
        logits = normed @ unembed.T  # (vocab,)
        ranks = {}
        for name, tid in target_ids.items():
            rank = (logits > logits[tid]).sum().item() + 1  # 1-indexed rank
            ranks[name] = rank
        top1_id = int(logits.argmax())
        top1_tok = tokenizer.decode([top1_id])
        results.append((layer_idx, ranks, top1_tok))
    return results, vocab_size


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    full_text = build_full_text(tokenizer, PREFIX_A)
    results, vocab_size = logit_lens_trace(model, tokenizer, full_text, device,
                                            target_tokens=[NEG_TOKEN, POS_TOKEN])
    print(f"vocab size: {vocab_size}, n_layers (incl. embedding): {len(results)}\n")
    print(f"{'layer':>5}  {'rank(שלא)':>10}  {'rank(שנ)':>9}  top1 prediction")
    for layer_idx, ranks, top1 in results:
        print(f"{layer_idx:>5}  {ranks[NEG_TOKEN]:>10}  {ranks[POS_TOKEN]:>9}  {top1!r}")


if __name__ == "__main__":
    main()
