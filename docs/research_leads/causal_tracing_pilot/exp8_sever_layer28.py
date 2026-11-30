"""
Root-cause Experiment, Step 4: sever attention vs MLP within the final layer
(layer 28 / index 27) to see which sub-component actually carries the
causal "repetition helps" signal found in exp7.

For the corrupted (error) run, patch ONLY the self_attn output (from the
clean/working run) into the residual stream at the last-token position,
leaving the MLP computed normally on the (still-corrupted) input -- and vice
versa. Whichever single-component patch reproduces most of the full-layer
effect (+1.475 shift found in exp7) is the component responsible.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
FINAL_LAYER_IDX = 27  # 0-indexed -- the 28th and last decoder layer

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
def capture_submodule_outputs(model, tokenizer, prefix_text, device, layer_idx):
    enc = tokenizer(prefix_text, return_tensors="pt").to(device)
    captured = {}

    def attn_hook(module, inputs, output):
        captured["attn"] = output[0][0, -1, :].clone()

    def mlp_hook(module, inputs, output):
        captured["mlp"] = output[0, -1, :].clone()

    h1 = model.model.layers[layer_idx].self_attn.register_forward_hook(attn_hook)
    h2 = model.model.layers[layer_idx].mlp.register_forward_hook(mlp_hook)
    model(**enc)
    h1.remove()
    h2.remove()
    return captured, enc["input_ids"].shape[1]


class SubmoduleOverwriteHook:
    def __init__(self, position, clean_vec, is_tuple):
        self.position = position
        self.clean_vec = clean_vec
        self.is_tuple = is_tuple

    def __call__(self, module, inputs, output):
        if self.is_tuple:
            hs = output[0]
            hs[0, self.position, :] = self.clean_vec
            return (hs,) + output[1:]
        else:
            output[0, self.position, :] = self.clean_vec
            return output


@torch.no_grad()
def continuation_logprob_sever(model, tokenizer, corrupted_prefix_text, continuation, device,
                                layer_idx, patch_position, patch_which, clean_vals):
    """patch_which: None (baseline), 'attn', 'mlp', or 'both'"""
    prefix_ids = tokenizer(corrupted_prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)

    handles = []
    if patch_which in ("attn", "both"):
        hook = SubmoduleOverwriteHook(patch_position, clean_vals["attn"], is_tuple=True)
        handles.append(model.model.layers[layer_idx].self_attn.register_forward_hook(hook))
    if patch_which in ("mlp", "both"):
        hook = SubmoduleOverwriteHook(patch_position, clean_vals["mlp"], is_tuple=False)
        handles.append(model.model.layers[layer_idx].mlp.register_forward_hook(hook))

    try:
        out = model(full_ids)
    finally:
        for h in handles:
            h.remove()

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

    clean_vals, _ = capture_submodule_outputs(model, tokenizer, clean_text, device, FINAL_LAYER_IDX)
    corrupted_len = tokenizer(corrupted_text, return_tensors="pt").input_ids.shape[1]
    patch_position = corrupted_len - 1

    for patch_which in [None, "attn", "mlp", "both"]:
        lp_neg = continuation_logprob_sever(model, tokenizer, corrupted_text, NEG_CONT, device,
                                             FINAL_LAYER_IDX, patch_position, patch_which, clean_vals)
        lp_pos = continuation_logprob_sever(model, tokenizer, corrupted_text, POS_CONT, device,
                                             FINAL_LAYER_IDX, patch_position, patch_which, clean_vals)
        diff = lp_neg - lp_pos
        label = patch_which if patch_which else "BASELINE (no patch)"
        marker = "  <-- NEG preferred" if diff > 0 else ""
        print(f"{label:>20}:  logprob NEG={lp_neg:.3f}  POS={lp_pos:.3f}  NEG-POS={diff:.3f}{marker}")


if __name__ == "__main__":
    main()
