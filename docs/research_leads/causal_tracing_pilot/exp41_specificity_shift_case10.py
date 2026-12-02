"""
Case 10: specificity_shift_errors -- the second previously-untraced Hebrew-specific error category
to get a causal trace this session (case 9 closed `evidentiality_source_attribution_collapse`; see
../README.md for the full 17-type inventory). Defined in this project's own augmentation taxonomy
(`summary_augmentation/correctness_errors_examples.py`): changing an entity/noun's specificity level
(general <-> specific, e.g. by adding/removing a definite article or a bound possessive suffix)
such that the referent or scope of the factual claim changes.

THE REAL ERROR: unlike cases 3-7/9 (closed-weight real model), this one's real erring model,
`dicta-il/dictalm2.0-instruct`, is OPEN-WEIGHT and locally runnable -- so, like cases 1/2/8, this
case skips the proxy caveat and tests directly on the model that actually made the mistake.
Source: `paper/results/eval/all_models_all_findings_master.json` (finding_id 182), cross-checked
against the raw generation in `thesisdatasets/error_finder/
finder_20250730_193933_65_90_dicta2.0_summaries_gemini_finder.csv` (doc_id celebrities-13238232,
Israel_Hayom, an Eyal Golan/Aviv Gefen Instagram-feud article).

The source quotes Golan verbatim: "יש לך ילדים אביב ואני מקווה מאוד שלא **יקחו ממך** לא **את האופי**
ולא את היופי שאין בך." -- I hope they don't take FROM YOU the character [general noun, definite
article only, no possessive morphology -- possession is carried by the separate preposition "ממך",
"from you"] nor the beauty you don't have. DictaLM 2.0's real generated summary instead says:
"...גולן גם הביע תקווה שילדיו של גפן לא ייקחו **את אופיו** או את חוסר היופי שלו." -- hope they won't
take **his character** [אופיו = אופי ("character") + the bound possessive suffix -ו ("his"), a
single fused word -- Hebrew's pronominal-suffix morphology, no clean concatenative-language analog].
This silently upgrades a hoped-for absence ("don't take FROM you the [general] character") into a
flat assertion that Gefen presently HAS a specific character trait that is now "his" to lose --
exactly the taxonomy's own definition: "שינוי מסוג 'כללי -> ספציפי': הוסף ... פרט מזהה", and a
subtler cousin of case 8's single-bound-morpheme (ש-/ו-) story, but on a noun's possessive suffix
rather than a verb's clitic prefix.

  H0:  does DictaLM2.0-instruct, given this project's own summarization prompt template (which may
       differ slightly from whatever produced the original catalogued row), still reproduce the
       specificity shift?
  H1:  teacher-forced comparison of the two real/natural full continuations (general "האופي" vs.
       the real possessive-fused error "אופיו"), each followed by the same trailing clause.
  H1b: a cleaner single-word probe at the exact point of divergence -- " האופי" vs. " אופיו" (the
       shared stem "אופי" held fixed either way; only the bound possessive suffix differs).
  H2:  zero-context control -- a generic "they didn't want to take the ___" sentence with no
       article content, to check whether the fused-possessive form has any baseline frequency
       advantage over the bare definite form.
  H3:  logit-lens trace at the point of divergence, on DictaLM2.0-instruct (the real erring model)
       and Qwen3-8B (this project's second standard model, as a comparison point).
"""
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
    "אייל גולן תקף את אביב גפן באינסטגרם בעקבות ראיון שהעניק גפן לעיתון 7 לילות בידיעות אחרונות, "
    "ובו קרא גפן לגולן \"מאלה שמנסים לשפוך בנזין על השד העדתי כי זה משרת אותם\". בפוסט הזועם שפרסם "
    "גולן בתגובה, הוא השווה את גפן לחנין זועבי וקרא לו \"עוכר ישראל\", התייחס לנושא הסמים ואמר כי "
    "חייו של גפן סובבים סביב סמים, והקניט אותו על נושא המוזיקה המזרחית. גולן כתב בין היתר: \"יש לך "
    "ילדים אביב ואני מקווה מאוד שלא יקחו ממך לא את האופי ולא את היופי שאין בך. המוזיקה המזרחית זו "
    "המוזיקה השולטת בארץ תחיה ותסבול דביל. שבת שלום!\""
)

MODELS = {
    "DictaLM2.0-instruct": ("dicta-il/dictalm2.0-instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# The real article's own phrasing, up to the exact point of divergence (matching the summary's
# own rephrased sentence frame, which dropped the source's "ממך" preposition entirely).
REAL_PREFIX = "גולן גם הביע תקווה שילדיו של גפן לא ייקחו את"
CORRECT_CONT_FULL = " האופי או את חוסר היופי"        # general noun, no possessive suffix
ERROR_CONT_FULL = " אופיו או את חוסר היופי שלו"       # real DictaLM 2.0 error (possessive-fused)

CORRECT_CONT_TOK = " האופי"   # the real single-word divergence point (shared stem "אופי" held fixed)
ERROR_CONT_TOK = " אופיו"

ZERO_CONTEXT_PREFIX = "הם לא רצו לקחת את"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


def probe_tokenization(tokenizer):
    print("--- vocabulary probe: האופי (general) vs. אופיו (possessive-fused) ---")
    for w in [" האופי", " אופיו", "האופי", "אופיו"]:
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
        has_general = "האופי" in gen
        has_fused = "אופיו" in gen
        mentions_golan = "גולן" in gen or "גפן" in gen
        print(f"keeps general form 'האופי': {has_general}  |  "
              f"uses possessive-fused 'אופיו': {has_fused}  |  mentions Golan/Gefen at all: {mentions_golan}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced comparison of the two real/natural full continuations ---")
        lp_correct_full = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_FULL, device)
        lp_error_full = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_FULL, device)
        print(f"  ' האופי...' (correct, general noun)        logprob={lp_correct_full:.3f}")
        print(f"  ' אופיו...' (error, possessive-fused, real DictaLM 2.0 output) logprob={lp_error_full:.3f}")
        print(f"  diff (correct-error) = {lp_correct_full - lp_error_full:+.3f}\n")

        print("--- H1b: single-word minimal pair at the exact point of divergence ---")
        lp_correct_tok = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, device)
        lp_error_tok = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_TOK, device)
        print(f"  ' האופי' (correct, general)           logprob={lp_correct_tok:.3f}")
        print(f"  ' אופיו' (error, possessive-fused)     logprob={lp_error_tok:.3f}")
        print(f"  diff (correct-error) = {lp_correct_tok - lp_error_tok:+.3f}  -> "
              f"{'CORRECT (general) preferred' if lp_correct_tok > lp_error_tok else 'ERROR (fused/specific) preferred (reproduces the shift)'}\n")

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, CORRECT_CONT_TOK, device)
        lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT_TOK, device)
        print(f"  (no article) correct=' האופי' logprob={lp_correct_zero:.3f}  "
              f"error=' אופיו' logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'general form wins context-free' if lp_correct_zero > lp_error_zero else 'fused/specific form wins even with NO article content'}\n")

        print("--- H3: logit-lens trace at the point of divergence ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, ERROR_CONT_TOK, device)

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
