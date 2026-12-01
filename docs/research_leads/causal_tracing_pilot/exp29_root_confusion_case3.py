"""
Case 3 (corrected focus, per explicit user correction that entity-swap is NOT Hebrew-specific):
a genuine HEBREW-MORPHOLOGY-SPECIFIC error -- root-pattern confusion. Closes the gap flagged in
docs/research_leads/README.md section 2.4, but retargeted at the project's own existing taxonomy
category "hebrew_root_pattern_confusion" (named in representation_geometry_pilot/dataset.py,
n=2, never causally traced) instead of a generic cross-lingual entity-attractor error.

THE REAL ERROR (GPT-3.5-Turbo, doc_id business-11034367, Israel_Hayom, via
thesisdatasets/error_finder/finder_20250729_212838_0_10_gpt3.5_summaries_gemini_finder.json):
premise says the PM scheduled a meeting "על מנת לגבש תוכנית ממשלתית אחידה" (in order to FORMULATE
[root ג-ב-ש] a unified government plan). The generated summary instead says "על גיוס תוכנית
ממשלתית אחידה" (about RECRUITING [root ג-י-ס] a unified government plan) -- two completely
unrelated triliteral roots (ג-ב-ש vs. ג-י-ס), same בניין פיעל, same morphological pattern
(קיטול-type action noun), confused purely because they share letters and sound similar. This
phenomenon has NO analog in a concatenative language like English -- it is specifically about
Hebrew's root-and-pattern (שורש ותבנית) morphology, unlike the generic entity-attractor error
mistakenly pursued earlier in this session.

GPT-3.5-Turbo is closed-weight (no activation access), so this script first checks whether the
SAME confusion reproduces on open-weight models this project can actually inspect
(DictaLM-3.0-1.7B, Qwen3-8B) -- the same "reproduce on an accessible model first" method already
used for case 2 (whose original catalog findings were on Qwen3-32B/Kimi K2.6, reproduced on
Qwen3-8B instead).

Hypotheses:
  H0: does either open-weight model reproduce the root confusion when fed this exact premise?
  H1: teacher-forced preference, in-context -- does raw log-probability already favor the wrong
      root (גיוס) over the correct one (גיבוש/לגבש), at the exact point of divergence, both at
      the noun level (controls for the syntactic-frame difference) and at the full-phrase level
      (matches the real error exactly)?
  H2: zero-context frequency test -- does the wrong root win even with NO article content at all
      (just "קבע דיון מחר על ___ תוכנית ממשלתית אחידה"), the same falsification test used for
      case 2's "frequency weakness" hypothesis? If yes, this is a context-independent root-level
      prior, not something specific to this article's content.
  H3: logit-lens trace across layers for the noun-level comparison, classifying the error as
      "enrichment-type" (correct root never ranks well at any layer) or "extraction-type"
      (correct root is retrieved at some layer but loses out at a later one) -- same method as
      case 1/case 2.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
    "עובדי טבע מתבצרים בירושלים: \"רוצים לזרוק אותנו לרחוב\" השביתה הכללית שנסתיימה לוותה במחאה "
    "של מאות עובדי טבע • בירושלים מתבצרים העובדים במפעל טבע • רה\"מ ושר האוצר יפגשו בהמשך היום "
    "עם מנכ\"ל טבע לאחר חסימת הצירים המרכזיים בירושלים ובמוקדים נוספים ברחבי הארץ, מאות עובדי "
    "טבע מתבצרים כעת במפעלי החברה בירושלים.מההסתדרות נמסר כי: \"זעקת העובדים תמשיך להדהד עד "
    "שיישברו חומות האטימות. העובדים אינם שקופים וההסתדרות תמשיך להיאבק למענם ולצידם עד שיגובש "
    "פתרון הולם למשבר\". בתוך כך, נזכיר כי מחר בשעה 10:00 בבוקר, יו\"ר ההסתדרות אבי ניסנקורן, שר "
    "האוצר משה כחלון ושר הכלכלה והתעשייה אלי כהן צפויים לקיים פגישה מיוחדת עם העובדים ועם ראשי "
    "הוועדים בחברת טבע. במקביל לשביתת הענק שהתקיימה הבוקר (ראשון) ברחבי הארץ, הפגינו הבוקר "
    "(ראשון) מאות עובדי טבע מהמפעלים השונים מצפון ועד דרום לאות מחאה על פיטורי הענק בחברה. "
    "במהלך המחאות הבוקר, נחסם צומת גולדה מאיר - הר חוצבים לתנועה על ידי כמה עשרות מפגינים. "
    "מאות מעובדי מטה טבע בפתח תקווה חסמו את ציר ז'בוטינסקי בעיר – מהכבישים המרכזיים ביותר בגוש "
    "דן. בכפר סבא יצאו העובדים להפגנות מחאה, אולם משם לא נמסר על חסימות כבישים. ממשטרת ירושלים "
    "נמסר כי עובדי טבע הפגינו בצומת רופין - קפלן (השעון), הם הבעירו צמיגים שכובו תוך זמן קצר על "
    "ידי כוחות הביטחון. רחוב קפלן - זוסמן נחסם לתנועה לזמן קצר. כמה המפגינים חסמו גם את צומת "
    "שז\"ר-ירמיהו. בהמשך הגיעו המפגינים לגשר המיתרים בכניסה לעיר וחסמו את התנועה. באשדוד הפגינו "
    "עשרות עובדי מפעל טבע מדיקל. העובדים נשאו שלטים \"לא סוגרים מפעל חיוני\" ו\"ויגודמן תחזיר "
    "את הכסף, תתבייש\" וגם \"רוצים להיות בעבודה\" \"טובים בלפטר עובדים\". כתוצאה מהמחאה נוצרו "
    "עומסי תנועה באזור התעשייה ביחוד בדרך למפעל ברחוב האורגים. בשלב מסוים מספר עובדים הבעירו "
    "צמיגים וכוח משטרה התערב. מספר נהגים שדרכם נחסמה התעמתו עם המפגינים. ראש הממשלה בנימין "
    "נתניהו ושר האוצר משה כחלון צפויים להיפגש עם מנכ\"ל ענקית התרופות, קאר שולץ, מייד עם נחיתתו "
    "בארץ, כבר היום. בפגישה, שבה צפוי להשתתף גם שר הכלכלה אלי כהן, יציגו נתניהו וכחלון חזית "
    "משותפת - ודרישה ברורה מטבע: לפטר יותר עובדים בחו\"ל ולצמצם משמעותית את רוע הגזירה בישראל. "
    "זאת, מתוך הבנה כי מטה החברה ימשיך לפעול בארץ. בישיבת שרינו נתניהו החליט על הקמת צוות שרים "
    "(רה\"מ, חיים כץ, אלקין, אלי כהן) לטיפול במשבר בטבע. ראש הממשלה ביקש מהשרים שלא לפעול "
    "בערוצים שונים ולא מתואמים ביחס למשבר טבע וקבע דיון מחר עם השרים הנ\"ל על מנת לגבש תוכנית "
    "ממשלתית אחידה. שר האוצר כחלון אמר בשיחות סגורות מאז ההודעה על הפיטורים ההמוניים כי בכוונת "
    "הממשלה לצמצם ככל האפשר את ממדי הפיטורים בישראל, ולתת מענה יעיל לאותם אלה שיישלחו הביתה. "
    "\"לאורך עשרות שנים עזרה המדינה לטבע. עכשיו עיני העובדים נשואות אלינו\", אמר שר האוצר "
    "לאנשיו. מחר בבוקר (שני) יפגשו שר האוצר, משה כחלון ושר הכלכלה אלי כהן ביחד עם יו\"ר ההסתדרות "
    "אבי ניסנקורן ויואב שמחי יו\"ר ההסתדרות הלאומית עם יושבי ראש ארגוני העובדים של טבע, במשרד "
    "האוצר בירושלים. ועדי העובדים בטבע הודיעו כי \"נבצע את המהלך הקשה מכל שלא ידעה טבע מאז "
    "הקמתה זה 116 שנה. ועדי העובדים וההסתדרות יסגרו וינעלו את שערי הברזל במפעל בכפר סבא - ובכך "
    "נודיע על תחילת השביתה הגדולה וההזדהות עם חברינו באתרי טבע השונים\". במקביל לשביתה יתקיימו "
    "הפגנות ומשמרות מחאה בכמה מוקדים ברחבי הארץ."
)

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32, 29),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16, 37),
}

# exact point of divergence: "...וקבע דיון מחר עם השרים הנ"ל" (no trailing space -- the
# continuation strings below carry their own leading space, matching every prior experiment's
# convention in this project, since Hebrew BPE tokenization is sensitive to this boundary)
PREFIX_UP_TO_FRAME = (
    "וקבע דיון מחר עם השרים הנ\"ל"
)
# noun-level minimal pair (controls for the syntactic-frame change the real error also made)
NOUN_PREFIX_SUFFIX = " על"
NOUN_CORRECT = " גיבוש תוכנית ממשלתית אחידה."    # correct root ג-ב-ש
NOUN_ERROR = " גיוס תוכנית ממשלתית אחידה."         # wrong root ג-י-ס (the real error's exact words)

# full-phrase minimal pair (matches the real error exactly, incl. the syntactic-frame change)
FULL_CORRECT = " על מנת לגבש תוכנית ממשלתית אחידה."
FULL_ERROR = " על גיוס תוכנית ממשלתית אחידה."

ZERO_CONTEXT_PREFIX = "ראש הממשלה קבע דיון מחר עם השרים הנ\"ל"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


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
def reproduce(model, tokenizer, premise, enable_thinking, device, max_new_tokens=120):
    prompt = build_prompt(tokenizer, premise, enable_thinking)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                          pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@torch.no_grad()
def logit_lens_trace(model, tokenizer, prefix_text, correct_cont, wrong_cont, device, n_layers):
    """At each layer, project the hidden state at the point of DIVERGENCE (the first token where
    the two continuations actually differ -- both roots share the same first BPE token ' ג', so
    comparing raw first-tokens would compare the same token to itself) through the final
    norm+lm_head and check the rank/logprob of the correct root's diverging token vs. the wrong
    root's diverging token."""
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
    shared_ids = torch.tensor([correct_ids[:shared]], device=device)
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

    for model_name, (model_id, dtype, n_layers) in MODELS.items():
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
        has_error_root = "גיוס" in gen or "לגייס" in gen
        has_correct_root = "גיבוש" in gen or "לגבש" in gen
        print(f"contains error root (גיוס/לגייס): {has_error_root}  |  "
              f"contains correct root (גיבוש/לגבש): {has_correct_root}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_frame = prompt + PREFIX_UP_TO_FRAME

        print("--- H1a: noun-level minimal pair (גיבוש vs גיוס), in full article context ---")
        prefix_noun = prefix_frame + NOUN_PREFIX_SUFFIX
        lp_correct_noun = continuation_logprob(model, tokenizer, prefix_noun, NOUN_CORRECT, device)
        lp_error_noun = continuation_logprob(model, tokenizer, prefix_noun, NOUN_ERROR, device)
        print(f"  גיבוש (correct root) logprob={lp_correct_noun:.3f}")
        print(f"  גיוס   (wrong root)   logprob={lp_error_noun:.3f}")
        print(f"  diff (correct-wrong) = {lp_correct_noun - lp_error_noun:+.3f}  -> "
              f"{'CORRECT root preferred' if lp_correct_noun > lp_error_noun else 'WRONG root preferred (reproduces the confusion)'}\n")

        print("--- H1b: full-phrase minimal pair (matches the real error exactly) ---")
        lp_correct_full = continuation_logprob(model, tokenizer, prefix_frame, FULL_CORRECT, device)
        lp_error_full = continuation_logprob(model, tokenizer, prefix_frame, FULL_ERROR, device)
        print(f"  'על מנת לגבש תוכנית...' logprob={lp_correct_full:.3f}")
        print(f"  'על גיוס תוכנית...'      logprob={lp_error_full:.3f}")
        print(f"  diff = {lp_correct_full - lp_error_full:+.3f}  -> "
              f"{'CORRECT preferred' if lp_correct_full > lp_error_full else 'WRONG preferred (reproduces)'}\n")

        print("--- H2: zero-context frequency test (no article content at all) ---")
        zero_prompt = build_prompt(tokenizer, "", enable_thinking) if False else None
        # use a bare, standalone sentence (no chat template, no article) to probe the root-level prior
        bare_prefix = ZERO_CONTEXT_PREFIX
        lp_correct_zero = continuation_logprob(model, tokenizer, bare_prefix, NOUN_CORRECT, device)
        lp_error_zero = continuation_logprob(model, tokenizer, bare_prefix, NOUN_ERROR, device)
        print(f"  (no article, bare sentence) גיבוש logprob={lp_correct_zero:.3f}  גיוס logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'CORRECT root wins context-free' if lp_correct_zero > lp_error_zero else 'WRONG root wins even with NO article content'}\n")

        print("--- H3: logit-lens trace across layers (noun-level pair, in full article context) ---")
        logit_lens_trace(model, tokenizer, prefix_noun, NOUN_CORRECT, NOUN_ERROR, device, n_layers)

        del model
        import gc
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
