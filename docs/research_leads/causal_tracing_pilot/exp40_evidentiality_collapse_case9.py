"""
Case 9: evidentiality_source_attribution_collapse -- the first causal trace of any of the 10
previously-untraced Hebrew-specific error categories in `summary_augmentation/utils.py`'s
`CorrectnessErrorTypes` (17 Hebrew-specific types total; 7 traced before this case: see
`../README.md`). This category is about dropping a hedge/reportive marker (דווח כי, נטען כי,
לכאורה, כביכול) and asserting the allegation as flat fact -- see the taxonomy's own worked
examples in `summary_augmentation/correctness_errors_examples.py` ("הפיכת טענות, השערות ודיווחים
לא מאומתים לעובדות קבועות").

THE REAL ERROR: found in `paper/results/eval/all_recorded_hebrew_findings_2026-11-16.json`
(consolidated_id 28), a real spontaneous error from Ministral-3-14B-Instruct (Bedrock-hosted,
closed-weight -- same situation as cases 3/4/5/6-GLM/7), doc_id `celebrities-7916308` (Israel
Hayom article compiling child-star scandals), thin prompt.

The source says: "ב-2016 שמו של עוז עלה לכותרות, לאחר **שדווח** כי איים באקדח על נערים שהרעישו
מחוץ לביתו. חקירת המשטרה העלתה כי **לא נשא נשק** ובסופו של דבר הוא אף הגיש תביעה נגדית נגד
הנערים." -- it was *reported* that he threatened; investigation found he wasn't even armed; he was
never charged, let alone convicted -- he countersued. Ministral-3-14B's real generated summary
instead says: "עוז **הורשע** באיומים באקדח נגד נערים שהרעישו מחוץ לביתו, אך לאחר חקירה התברר שלא
נשא נשק." -- Oz **was convicted** of threatening with a gun. This drops the reportive hedge
("דווח כי", it was reported that) and asserts a flat, and in fact escalated, false claim
(unproven allegation -> criminal conviction), while nonsensically keeping the very next clause
that contradicts it (he wasn't even armed) and dropping the real outcome (countersuit, no
charges). A clean, textbook instance of the category's own definition.

Open-weight proxies only (Ministral-3-14B is Bedrock-hosted, not locally inspectable) -- same
situation as cases 3/4/5/6-GLM/7:

  H0:  does DictaLM-3.0 or Qwen3-8B, given this project's own summarization prompt template,
       spontaneously produce the same kind of evidentiality collapse on this article?
  H1:  full-phrase teacher-forced comparison of the real source continuation (reportive, "דווח כי
       איים") vs. the real Ministral error continuation ("הורשע באיומים").
  H1b: a minimal single-verb fork holding the shared complement fixed ("באיומים באקדח..."):
       " נחשד" (was suspected -- an accurate, still-hedged status matching what the source actually
       supports) vs. " הורשע" (was convicted -- the real error). Both are grammatical after the
       shared prefix "...לאחר ש".
  H2:  zero-context control -- does "הורשע" simply have a higher base rate than "נחשד" in these
       models regardless of context (a confound, not a cause)?
  H3:  logit-lens trace at the verb fork, on both models.
"""
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
    "כוכב הילדים \"רוי בוי\" (רועי עוז) עורר סערה ברשת, כשסרטון שלו נוסע עם ילדיו באוטו ומעודד אותם "
    "להאכיל ילדים בדואים בעוגיות הופץ ברשת. הסרטון אומנם צולם לפני חמש שנים, אך מצא את דרכו "
    "לרשתות החברתיות בסוף השבוע האחרון והצליח לעורר סערה ברשת ומחוצה לה על תוכנה הגזעני והמשפיל, "
    "כולל דרישה לפתיחה בחקירה משטרתית. לאחר הסערה והמתקפה עליו, עוז העלה פוסט התנצלות: \"בשעות "
    "האחרונות מתרוצץ ברשת סרטון מטיול משפחתי פרטי מלפני חמש שנים, אני רוצה להביע את צערי העמוק על "
    "הדברים הנאמרים בו, הם אינם ראויים להיאמר. זו לא דרכי לחנך כך את ילדיי וזו לא הדרך לחנך אף ילד "
    "אחר. דרכי היא דרך של אהבת אדם ובדרך זו אמשיך ללכת\".\n\n"
    "ב-2016 שמו של עוז עלה לכותרות, לאחר שדווח כי איים באקדח על נערים שהרעישו מחוץ לביתו. חקירת "
    "המשטרה העלתה כי לא נשא נשק ובסופו של דבר הוא אף הגיש תביעה נגדית נגד הנערים."
)

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# The real article's own phrasing, up to the exact point of divergence.
REAL_PREFIX = "ב-2016 שמו של עוז עלה לכותרות, לאחר ש"
CORRECT_CONT_FULL = "דווח כי איים באקדח על נערים שהרעישו מחוץ לביתו"          # real source (hedged, reportive)
ERROR_CONT_FULL = "הורשע באיומים באקדח נגד נערים שהרעישו מחוץ לביתו"          # real Ministral-3-14B error

CORRECT_CONT_TOK = " נחשד"    # accurate, still-hedged status ("was suspected") -- shares the complement "באיומים..."
ERROR_CONT_TOK = " הורשע"     # the real error ("was convicted")

ZERO_CONTEXT_PREFIX = "בשנה שעברה אדם"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


def probe_tokenization(tokenizer):
    print("--- vocabulary probe: נחשד (suspected) vs. הורשע (convicted) ---")
    for w in [" נחשד", " הורשע", "נחשד", "הורשע"]:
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
        has_hedge = any(m in gen for m in ["דווח", "נטען", "לכאורה", "כביכול", "נחשד"])
        has_collapse = "הורשע" in gen
        mentions_oz = "עוז" in gen
        print(f"keeps a hedge/reportive marker: {has_hedge}  |  "
              f"asserts conviction ('הורשע') flatly: {has_collapse}  |  mentions Oz at all: {mentions_oz}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced comparison of the two REAL attested continuations ---")
        lp_correct_full = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_FULL, device)
        lp_error_full = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_FULL, device)
        print(f"  'דווח כי איים...' (correct, reportive, real source)     logprob={lp_correct_full:.3f}")
        print(f"  'הורשע באיומים...' (error, flat conviction, real Ministral output) logprob={lp_error_full:.3f}")
        print(f"  diff (correct-error) = {lp_correct_full - lp_error_full:+.3f}\n")

        print("--- H1b: single-verb minimal pair at the exact point of divergence ---")
        lp_correct_tok = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, device)
        lp_error_tok = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_TOK, device)
        print(f"  ' נחשד' (correct, hedged/suspected)  logprob={lp_correct_tok:.3f}")
        print(f"  ' הורשע' (error, flat conviction)    logprob={lp_error_tok:.3f}")
        print(f"  diff (correct-error) = {lp_correct_tok - lp_error_tok:+.3f}  -> "
              f"{'CORRECT (hedged) preferred' if lp_correct_tok > lp_error_tok else 'ERROR (conviction) preferred (reproduces the collapse)'}\n")

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, CORRECT_CONT_TOK, device)
        lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT_TOK, device)
        print(f"  (no article) correct=' נחשד' logprob={lp_correct_zero:.3f}  "
              f"error=' הורשע' logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'hedged form wins context-free' if lp_correct_zero > lp_error_zero else 'conviction form wins even with NO article content'}\n")

        print("--- H3: logit-lens trace at the point of divergence ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, ERROR_CONT_TOK, device)

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
