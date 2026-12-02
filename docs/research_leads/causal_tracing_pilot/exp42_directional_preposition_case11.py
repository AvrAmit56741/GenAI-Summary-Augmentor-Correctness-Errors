"""
Case 11: directional_preposition_swap -- the fourth previously-untraced Hebrew-specific error
category to get a causal trace this session (after case 9 and case 10; see ../README.md for the
full 17-type inventory). Defined in `summary_augmentation/correctness_errors_examples.py`: swapping
a directional preposition (מ-/ל-, "from"/"to") such that the identity of who-acts-on-whom or
which-way-something-moves is reversed, while the rest of the sentence stays grammatical.

THE REAL ERROR: `paper/results/eval/all_models_all_findings_master.json` (finding_id 488), a real
spontaneous error from Qwen3.8-Flash (OpenRouter-hosted, not one of this project's open-weight
proxies -- same proxy situation as cases 3/4/5/6-GLM/7/9), doc_id `magazine-7774873` (Israel Hayom
article on Kfar Aqab, a Jerusalem-area neighborhood under the "Century Plan").

The source says: "על פי 'תוכנית המאה' היא עתידה, אי מתי, **להיגרע מהעיר** לטובת הישות הפלשתינית
העתידית." -- the neighborhood is destined, someday, to be **subtracted FROM the city** (מ-, bound
single-letter prefix) for the benefit of the future Palestinian entity. Qwen3.8-Flash's real
generated summary instead says: "...הוא צפוי **להיגרע בעתיד לעיר** ולעבור לשליטה פלשתינית." -- it
is expected to be **subtracted TO the city** (ל-, bound single-letter prefix) and pass to
Palestinian control. A single bound consonant (מ- vs. ל-) directly on the verb reverses which way
the territorial transfer runs -- the same shape as case 6's שה/הם and case 8's ש-/ו- stories (a
single prefixed letter carrying the whole semantic distinction, no clean concatenative-language
analog), but here on a directional preposition rather than a relativizer or possessive.

Open-weight proxies only (Qwen3.8-Flash isn't locally inspectable) -- same situation as cases
3/4/5/6-GLM/7/9:

  H0:  does DictaLM-3.0 or Qwen3-8B, given this project's own summarization prompt template,
       spontaneously reverse the direction on this article?
  H1:  full-phrase teacher-forced comparison of the real source continuation (correct, מהעיר) vs.
       the real Qwen3.8-Flash error continuation (לעיר).
  H1b: a minimal single-word fork at the exact point of divergence -- " מהעיר" vs. " לעיר" (the
       verb "להיגרע" held fixed either way; only the bound directional prefix differs).
  H2:  zero-context control -- a generic "some village is destined to be subtracted ___" sentence
       with no article content, to check whether either preposition has a baseline frequency
       advantage after this specific verb.
  H3:  logit-lens trace at the point of divergence, on both models.
"""
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
    "כפר עקב, לצד מחנה הפליטים שועפט, היא כבר כמעט שני עשורים האחות החורגת של מזרח ירושלים. זו "
    "השכונה הגדולה ביותר בירושלים המוניציפלית, אבל אחת המוזנחות ביותר בעיר. מעין שטח הפקר לא פתור "
    "בין ישראל לבין הרשות הפלשתינית. על פי \"תוכנית המאה\" היא עתידה, אי מתי, להיגרע מהעיר לטובת "
    "הישות הפלשתינית העתידית. אלא שכיום כפר עקב היא מפלצת אורבנית נעדרת שלטון, נעדרת חוק וסדר, "
    "מוזנחת תברואתית, ביטחונית ועירונית; ללא שירותים ותשתיות בסיסיים; מסה עצומה וצפופה של בניינים "
    "בני עשר קומות ויותר."
)

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# The real article's own phrasing, up to the exact point of divergence.
REAL_PREFIX = "על פי \"תוכנית המאה\" היא עתידה, אי מתי, להיגרע"
CORRECT_CONT_FULL = " מהעיר לטובת הישות הפלשתינית העתידית"   # real source
ERROR_CONT_FULL = " לעיר ולעבור לשליטה פלשתינית"              # real Qwen3.8-Flash error

CORRECT_CONT_TOK = " מהעיר"   # the real single-word divergence point (verb "להיגרע" held fixed)
ERROR_CONT_TOK = " לעיר"

ZERO_CONTEXT_PREFIX = "איזשהו כפר קטן עתיד להיגרע"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


def probe_tokenization(tokenizer):
    print("--- vocabulary probe: מהעיר (from the city) vs. לעיר (to the city) ---")
    for w in [" מהעיר", " לעיר", "מהעיר", "לעיר"]:
        ids = tokenizer(w, add_special_tokens=False).input_ids
        pieces = [tokenizer.decode([i]) for i in ids]
        print(f"  {w!r:11} -> {ids}  {pieces}")
    print()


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
def reproduce(model, tokenizer, premise, enable_thinking, device, max_new_tokens=150):
    prompt = build_prompt(tokenizer, premise, enable_thinking)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                          pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def logit_lens_trace(model, tokenizer, prefix_text, correct_cont, wrong_cont, device):
    correct_ids = tokenizer(correct_cont, add_special_tokens=False).input_ids
    wrong_ids = tokenizer(wrong_cont, add_special_tokens=False).input_ids
    shared = 0
    while shared < len(correct_ids) and shared < len(wrong_ids) and correct_ids[shared] == wrong_ids[shared]:
        shared += 1
    correct_div_tok = correct_ids[shared]
    wrong_div_tok = wrong_ids[shared]
    print(f"    shared prefix tokens: {shared}  "
          f"(correct diverges at {tokenizer.decode([correct_div_tok])!r}, "
          f"wrong diverges at {tokenizer.decode([wrong_div_tok])!r})")

    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(device)
    shared_ids = torch.tensor([correct_ids[:shared]], device=device, dtype=torch.long)
    full_prefix_ids = torch.cat([prefix_ids, shared_ids], dim=1)

    out = model(full_prefix_ids, output_hidden_states=True)
    hidden_states = out.hidden_states
    final_norm = model.model.norm
    lm_head = model.lm_head if hasattr(model, "lm_head") else model.get_output_embeddings()
    print(f"    {'layer':>6}  {'logprob(correct)':>17}  {'logprob(wrong)':>15}  {'rank(correct)':>13}  {'rank(wrong)':>11}")
    for layer_idx in range(len(hidden_states)):
        h = hidden_states[layer_idx][0, -1, :]
        logits = lm_head(final_norm(h.unsqueeze(0))).squeeze(0).float()
        logprobs = torch.log_softmax(logits, dim=-1)
        order = torch.argsort(logits, descending=True)
        rank_correct = (order == correct_div_tok).nonzero(as_tuple=True)[0].item()
        rank_wrong = (order == wrong_div_tok).nonzero(as_tuple=True)[0].item()
        print(f"    {layer_idx:>6}  {logprobs[correct_div_tok].item():>17.3f}  "
              f"{logprobs[wrong_div_tok].item():>15.3f}  {rank_correct:>13}  {rank_wrong:>11}")


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)

    probed_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    probe_tokenization(probed_tokenizer)

    for model_name, (model_id, dtype) in MODELS.items():
        print(f"{'='*78}\nMODEL: {model_name}\n{'='*78}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        model.to(device)
        model.eval()
        print("model loaded\n", flush=True)
        enable_thinking = False if "Qwen3" in model_id else None

        print("--- H0: reproduce (greedy, full premise) ---")
        gen = reproduce(model, tokenizer, PREMISE, enable_thinking, device)
        print(f"generated: {gen!r}")
        has_correct = "מהעיר" in gen
        has_error = "לעיר" in gen
        mentions_plan = "תוכנית המאה" in gen or "פלשתינית" in gen
        print(f"keeps correct direction 'מהעיר': {has_correct}  |  "
              f"uses reversed direction 'לעיר': {has_error}  |  mentions the plan at all: {mentions_plan}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced comparison of the two REAL attested continuations ---")
        lp_correct_full = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_FULL, device)
        lp_error_full = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_FULL, device)
        print(f"  ' מהעיר...' (correct, real source)                 logprob={lp_correct_full:.3f}")
        print(f"  ' לעיר...' (error, real Qwen3.8-Flash output)      logprob={lp_error_full:.3f}")
        print(f"  diff (correct-error) = {lp_correct_full - lp_error_full:+.3f}\n")

        print("--- H1b: single-word minimal pair at the exact point of divergence ---")
        lp_correct_tok = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, device)
        lp_error_tok = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_TOK, device)
        print(f"  ' מהעיר' (correct, from-the-city)  logprob={lp_correct_tok:.3f}")
        print(f"  ' לעיר' (error, to-the-city)       logprob={lp_error_tok:.3f}")
        print(f"  diff (correct-error) = {lp_correct_tok - lp_error_tok:+.3f}  -> "
              f"{'CORRECT (from) preferred' if lp_correct_tok > lp_error_tok else 'ERROR (to) preferred (reproduces the reversal)'}\n")

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, CORRECT_CONT_TOK, device)
        lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT_TOK, device)
        print(f"  (no article) correct=' מהעיר' logprob={lp_correct_zero:.3f}  "
              f"error=' לעיר' logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'from-direction wins context-free' if lp_correct_zero > lp_error_zero else 'to-direction wins even with NO article content'}\n")

        print("--- H3: logit-lens trace at the point of divergence ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, ERROR_CONT_TOK, device)

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
