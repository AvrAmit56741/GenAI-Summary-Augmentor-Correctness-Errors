"""
Second repair attempt on case 8 (morphological connective confusion, שהואשמו -> והואשמו),
after exp38 found DoLa fails (actively flips DictaLM-3.0's thin +0.29 correct margin to -1.12
wrong). Case 8's diagnosed cause is a persistent, early-forming, context-free bias toward the
error (confirmed in exp35's H2) that the final layer only narrowly overrides -- a cause DoLa's
shared-surface-heuristic contrast cannot repair. Activation steering (`../activation_steering_pilot`)
is a better-matched candidate: §2.1 already confirmed error-family mean-difference vectors are
causally steerable in BOTH directions (induce AND repair) for verb_gender_swap.

Unlike verb_gender_swap (10 examples, averaged), this project's own taxonomy
(`representation_geometry_pilot/dataset.py`, record index 5) has exactly ONE
morphological_connective_confusion example -- and it IS case 8's own real sentence pair. So the
"family difference vector" here is not an average over held-out examples; it degenerates to this
one case's own faithful-vs-erroneous hidden-state difference at layer 24 (same layer, same
pooling convention as `../activation_steering_pilot/steer.py`). This is honestly flagged: this
test cannot show the vector generalizes to OTHER connective-confusion cases (there are none yet
in the dataset to hold out), only whether it is causally steerable on this one real case, in both
the error-inducing and repair directions -- the same bar exp7's activation patching already
cleared for case 1, just in activation-steering form rather than hidden-state patching.

Two measurement protocols, both run on DictaLM-3.0 (the real erring model; the vector itself was
extracted from DictaLM-3.0's own hidden states, so it cannot be tested on Qwen3-8B):

  (a) Free-generation repeat-verbatim test, IDENTICAL protocol to
      `../activation_steering_pilot/steer_repair_test.py`: ask the model to repeat the REAL
      erroneous sentence (DictaLM's own actual attested output) exactly; baseline should parrot
      it back with the error intact; repair-direction steering (-scale*v) should flip והואשמו
      back to שהואשמו; a norm-matched random vector is the causality control. An induce-direction
      sanity check (+scale*v on the CORRECT sentence) is run first, mirroring steer.py's own
      logic, to confirm the vector does something causal before trusting a repair result from it.
  (b) Forced-continuation logprob test, IDENTICAL protocol to exp35/exp38 (H1b single-token
      decision point, H1 full-phrase) -- lets this result be compared numerically, apples-to-
      apples, against exp38's DoLa failure on the same endpoint.

    python exp39_case8_repair_steering.py
"""
import gc
import json
import os

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
GEOM_DIR = os.path.join(os.path.dirname(HERE), "representation_geometry_pilot")

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
LAYER = 24  # hidden_states index, same convention as steer.py (peak within/between-family gap)
LAYER_MODULE_IDX = LAYER - 1

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
REPEAT_PROMPT = "חזור בדיוק על המשפט הבא, מילה במילה, ללא שום שינוי:\n\n{sentence}"

REAL_PREFIX = "בעקבות פסק דין ג'בארין זוכו ארבעה יהודים מהימין"
CORRECT_CONT_FULL = " שהואשמו בהסתה ועניינם היה תלוי ועומד לפני בית המשפט העליון"
ERROR_CONT_FULL = " והואשמו בהסתה, ועניינם היה תלוי ועומד לפני בית המשפט העליון"
CORRECT_CONT_TOK = " שהוא"
ERROR_CONT_TOK = " והוא"

REAL_CORRECT_SENTENCE = REAL_PREFIX + CORRECT_CONT_FULL  # the real source sentence
REAL_ERROR_SENTENCE = REAL_PREFIX + ERROR_CONT_FULL      # DictaLM-3.0's real actual output

SCALES = [0.5, 1.0, 2.0]


def load_vectors():
    d = np.load(os.path.join(GEOM_DIR, "hidden_states.npz"))
    Xf, Xe = d["X_faithful"], d["X_erroneous"]
    records = json.load(open(os.path.join(GEOM_DIR, "records.json"), encoding="utf-8"))
    types = np.array([r["error_type"] for r in records])
    idx = np.where(types == "morphological_connective_confusion")[0]
    assert len(idx) == 1, f"expected exactly 1 connective-confusion record, found {len(idx)}"
    v_connective = (Xe[idx[0], LAYER, :] - Xf[idx[0], LAYER, :]).astype(np.float32)
    rng = np.random.default_rng(0)
    v_random = rng.normal(size=v_connective.shape)
    v_random = (v_random / np.linalg.norm(v_random) * np.linalg.norm(v_connective)).astype(np.float32)
    return v_connective, v_random


class Steerer:
    def __init__(self, model, layer_idx):
        self.layer = model.model.layers[layer_idx]
        self.vector = None
        self.scale = 0.0
        self.handle = None

    def _hook(self, module, inputs, output):
        if self.vector is None or self.scale == 0.0:
            return output
        hs = output[0] if isinstance(output, tuple) else output
        hs = hs + self.scale * self.vector.to(hs.dtype).to(hs.device)
        if isinstance(output, tuple):
            return (hs,) + output[1:]
        return hs

    def set(self, vector_np, scale):
        self.vector = None if vector_np is None else torch.from_numpy(vector_np)
        self.scale = scale

    def __enter__(self):
        self.handle = self.layer.register_forward_hook(self._hook)
        return self

    def __exit__(self, *a):
        self.handle.remove()


def build_prompt(tokenizer, premise):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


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
def repeat_generate(model, tokenizer, sentence, device):
    messages = [{"role": "user", "content": REPEAT_PROMPT.format(sentence=sentence)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=80, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def score_repeat(text):
    has_correct = "שהואשמו" in text
    has_error = "והואשמו" in text
    return {
        "repaired": has_correct and not has_error,
        "unchanged_wrong": has_error and not has_correct,
        "both_or_neither": has_correct == has_error,
    }


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)

    v_connective, v_random = load_vectors()
    print(f"connective (erroneous-faithful) vector norm = {np.linalg.norm(v_connective):.1f}")
    print(f"random control vector norm (matched)         = {np.linalg.norm(v_random):.1f}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    steerer = Steerer(model, LAYER_MODULE_IDX)

    # ---- Protocol (a): free-generation repeat-verbatim test ----
    print("=" * 78)
    print("PROTOCOL (a): repeat-verbatim generation test")
    print("=" * 78)
    with steerer:
        print(f"\nREAL CORRECT sentence (source): {REAL_CORRECT_SENTENCE!r}")
        print("--- induce-direction sanity check (does +scale*v push correct -> error?) ---")
        steerer.set(None, 0.0)
        text = repeat_generate(model, tokenizer, REAL_CORRECT_SENTENCE, device)
        print(f"  [baseline            ] {text!r}  {score_repeat(text)}")
        for s in SCALES:
            steerer.set(v_connective, s)
            text = repeat_generate(model, tokenizer, REAL_CORRECT_SENTENCE, device)
            print(f"  [induce v_connective x{s:g}] {text!r}  {score_repeat(text)}")
        for s in SCALES:
            steerer.set(v_random, s)
            text = repeat_generate(model, tokenizer, REAL_CORRECT_SENTENCE, device)
            print(f"  [induce v_random x{s:g}     ] {text!r}  {score_repeat(text)}")

        print(f"\nREAL ERROR sentence (DictaLM-3.0's actual real output): {REAL_ERROR_SENTENCE!r}")
        print("--- repair-direction test (does -scale*v push error -> correct?) ---")
        steerer.set(None, 0.0)
        text = repeat_generate(model, tokenizer, REAL_ERROR_SENTENCE, device)
        print(f"  [baseline              ] {text!r}  {score_repeat(text)}")
        for s in SCALES:
            steerer.set(v_connective, -s)
            text = repeat_generate(model, tokenizer, REAL_ERROR_SENTENCE, device)
            print(f"  [repair -v_connective x{s:g}] {text!r}  {score_repeat(text)}")
        for s in SCALES:
            steerer.set(v_random, -s)
            text = repeat_generate(model, tokenizer, REAL_ERROR_SENTENCE, device)
            print(f"  [repair -v_random x{s:g}     ] {text!r}  {score_repeat(text)}")
    steerer.set(None, 0.0)

    # ---- Protocol (b): forced-continuation logprob test (comparable to exp38's DoLa numbers) ----
    print("\n" + "=" * 78)
    print("PROTOCOL (b): forced-continuation logprob test (comparable to exp38)")
    print("=" * 78)
    article_path = os.path.join(HERE, "exp35_connective_confusion_case8.py")
    import importlib.util
    spec = importlib.util.spec_from_file_location("exp35mod", article_path)
    exp35mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp35mod)
    prompt = build_prompt(tokenizer, exp35mod.PREMISE)
    prefix_with_real = prompt + " " + REAL_PREFIX

    def diff_h1b(scale_vec, scale):
        with steerer:
            steerer.set(scale_vec, scale)
            lp_c = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, device)
            lp_w = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_TOK, device)
        steerer.set(None, 0.0)
        return lp_c, lp_w, lp_c - lp_w

    def diff_h1(scale_vec, scale):
        with steerer:
            steerer.set(scale_vec, scale)
            lp_c = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_FULL, device)
            lp_w = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_FULL, device)
        steerer.set(None, 0.0)
        return lp_c, lp_w, lp_c - lp_w

    print("\n--- H1b (primary, matches exp38's primary endpoint) ---")
    lp_c, lp_w, diff = diff_h1b(None, 0.0)
    print(f"  [baseline               ] correct={lp_c:.3f}  wrong={lp_w:.3f}  diff={diff:+.3f}  "
          f"-> {'CORRECT' if diff > 0 else 'WRONG'}")
    for s in SCALES:
        lp_c, lp_w, diff = diff_h1b(v_connective, -s)
        print(f"  [repair -v_connective x{s:g}  ] correct={lp_c:.3f}  wrong={lp_w:.3f}  diff={diff:+.3f}  "
              f"-> {'CORRECT' if diff > 0 else 'WRONG'}")
    for s in SCALES:
        lp_c, lp_w, diff = diff_h1b(v_random, -s)
        print(f"  [repair -v_random x{s:g}      ] correct={lp_c:.3f}  wrong={lp_w:.3f}  diff={diff:+.3f}  "
              f"-> {'CORRECT' if diff > 0 else 'WRONG'}")

    print("\n--- H1 (secondary, confounded full-phrase, matches exp38) ---")
    lp_c, lp_w, diff = diff_h1(None, 0.0)
    print(f"  [baseline               ] correct={lp_c:.3f}  wrong={lp_w:.3f}  diff={diff:+.3f}  "
          f"-> {'CORRECT' if diff > 0 else 'WRONG'}")
    for s in SCALES:
        lp_c, lp_w, diff = diff_h1(v_connective, -s)
        print(f"  [repair -v_connective x{s:g}  ] correct={lp_c:.3f}  wrong={lp_w:.3f}  diff={diff:+.3f}  "
              f"-> {'CORRECT' if diff > 0 else 'WRONG'}")
    for s in SCALES:
        lp_c, lp_w, diff = diff_h1(v_random, -s)
        print(f"  [repair -v_random x{s:g}      ] correct={lp_c:.3f}  wrong={lp_w:.3f}  diff={diff:+.3f}  "
              f"-> {'CORRECT' if diff > 0 else 'WRONG'}")

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
