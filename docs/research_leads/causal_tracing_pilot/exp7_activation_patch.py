"""
Root-cause Experiment, Step 3: real ROME-style activation patching, now that
we have a genuine working minimal pair for case 27:

  CORRUPTED (error) run: original premise ("...lo nitzach et Osalivan...")
    -> model prefers the POSITIVE (wrong) continuation.
  CLEAN (working) run: premise with the negation simply REPEATED
    ("...lo nitzach, af lo pa'am achat, lo nitzach...")
    -> model correctly prefers the NEGATED continuation.

Both runs share the identical downstream text (PREFIX_A + continuation) --
only the premise's phrasing of the historical fact differs. We patch the
CLEAN run's hidden state, at the single token position marking the end of
the premise+prefix (right before the continuation begins), into the
CORRUPTED run's forward pass -- one layer at a time -- and measure how much
each layer's restoration shifts the model's preference back toward the
correct negated continuation. The layer(s) with the largest shift are where
the "repetition helps" signal is causally used.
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

PREMISE_HEAD = (
    "הפעלת מדיה אינה נתמכת במכשיר זה. רוני אוסאליבן, אלוף חמש פעמים, נראה בצרות קשות "
    "במצב של 12-9, אך הצליח להשיג רצפים של 124, 88 ו-63 כדי להשוות. בארי הוקינס, המדורג "
    "11 בעולם, פספס את ההזדמנות הראשונה שלו במערכה המכרעת. אך לאחר שאוסאליבן נכנס לכדור "
    "בטעות, הוקינס השלים את הניצחון וישחק מול מרקו פו ברבע הגמר. הפעלת מדיה אינה נתמכת "
    "במכשיר זה. "
)
BASE_TAIL = (
    "עד למערכה המכרעת הזו בקרוסיבל, הוקינס, שנכנס למפגש האחרון כשהוא מוביל "
    "9-7, {neg_clause} את אוסאליבן ב-10 משחקים במשך 14 שנים. הניצחון היחיד שלו היה במפגש "
    "הראשון שלהם ב-2002."
)

PREMISE_CORRUPTED = PREMISE_HEAD + BASE_TAIL.format(neg_clause="לא ניצח")
PREMISE_CLEAN = PREMISE_HEAD + BASE_TAIL.format(neg_clause="לא ניצח, אף לא פעם אחת, לא ניצח")


def build_prefix_text(tokenizer, premise, prefix):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return prompt_text + " " + prefix


@torch.no_grad()
def capture_clean_states(model, tokenizer, prefix_text, device):
    enc = tokenizer(prefix_text, return_tensors="pt").to(device)
    out = model(**enc, output_hidden_states=True)
    # hidden_states[i] for i=0..n_layers is the state AFTER embedding (i=0) / after layer i (i>=1)
    last_tok_states = [h[0, -1, :].clone() for h in out.hidden_states]
    return last_tok_states, enc["input_ids"].shape[1]


class PatchHook:
    """Overwrites the hidden state at a fixed token position with a clean vector,
    after a specific decoder layer's forward computation."""
    def __init__(self, position, clean_vec):
        self.position = position
        self.clean_vec = clean_vec

    def __call__(self, module, inputs, output):
        if isinstance(output, tuple):
            hs = output[0]
            hs[0, self.position, :] = self.clean_vec
            return (hs,) + output[1:]
        else:
            output[0, self.position, :] = self.clean_vec
            return output


@torch.no_grad()
def continuation_logprob_with_patch(model, tokenizer, corrupted_prefix_text, continuation,
                                     device, patch_layer, clean_vec, patch_position):
    prefix_ids = tokenizer(corrupted_prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)

    handle = None
    if patch_layer is not None:
        if patch_layer == 0:
            target_module = model.model.embed_tokens
        else:
            target_module = model.model.layers[patch_layer - 1]
        hook = PatchHook(patch_position, clean_vec)
        handle = target_module.register_forward_hook(hook)

    try:
        out = model(full_ids)
    finally:
        if handle is not None:
            handle.remove()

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

    clean_text = build_prefix_text(tokenizer, PREMISE_CLEAN, PREFIX_A)
    corrupted_text = build_prefix_text(tokenizer, PREMISE_CORRUPTED, PREFIX_A)

    clean_states, clean_len = capture_clean_states(model, tokenizer, clean_text, device)
    corrupted_enc_len = tokenizer(corrupted_text, return_tensors="pt").input_ids.shape[1]
    print(f"clean prefix length: {clean_len} tokens, corrupted prefix length: {corrupted_enc_len} tokens")
    patch_position = corrupted_enc_len - 1  # last token of the corrupted prefix

    # baseline (no patch)
    lp_neg_base = continuation_logprob_with_patch(model, tokenizer, corrupted_text, NEG_CONT,
                                                    device, None, None, patch_position)
    lp_pos_base = continuation_logprob_with_patch(model, tokenizer, corrupted_text, POS_CONT,
                                                    device, None, None, patch_position)
    print(f"\nBASELINE (no patch): logprob NEG={lp_neg_base:.3f}  POS={lp_pos_base:.3f}  "
          f"diff(NEG-POS)={lp_neg_base - lp_pos_base:.3f}\n")

    n_layers = len(clean_states)  # 0..28 (embedding + 28 decoder layers)
    print(f"{'patch_layer':>12}  {'logprob NEG':>12}  {'logprob POS':>12}  {'NEG-POS':>8}  {'shift vs base':>14}")
    for layer_idx in range(n_layers):
        clean_vec = clean_states[layer_idx]
        lp_neg = continuation_logprob_with_patch(model, tokenizer, corrupted_text, NEG_CONT,
                                                   device, layer_idx, clean_vec, patch_position)
        lp_pos = continuation_logprob_with_patch(model, tokenizer, corrupted_text, POS_CONT,
                                                   device, layer_idx, clean_vec, patch_position)
        diff = lp_neg - lp_pos
        shift = diff - (lp_neg_base - lp_pos_base)
        marker = "  <-- NEG now preferred!" if diff > 0 else ""
        print(f"{layer_idx:>12}  {lp_neg:>12.3f}  {lp_pos:>12.3f}  {diff:>8.3f}  {shift:>14.3f}{marker}")


if __name__ == "__main__":
    main()
