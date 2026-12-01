"""
Case 5: noun_gender_swap -- closes a third gap from the Hebrew-morphology-category inventory in
../README.md (`noun_gender_swap`, n=7 real examples, never causally traced).

THE REAL ERROR (gpt-oss-20B, doc_id general-14268637, Israel_Hayom, found in
thesisdatasets/error_finder/finder_20250920_211710_50_100_ollama_gpt-oss-20b_summaries_gemini_finder.json,
index 51): the premise says Iren Bracha "...הכירה את בעלה גיארג מתיאש לוי..." (met her HUSBAND,
בעלה = masc. base noun בעל + fem. possessive suffix ה -- "her husband"). The generated summary
instead says "...פגשה את גיארג מתיאש לוי, שהפך לבעלתה..." (met Giorgy Mattias Levy, who became her
WIFE -- בעלתה = the noun's FEMININE construct form בעלת + the SAME fem. possessive suffix ה --
"her wife"). A single inserted letter (ת, the feminine marker) reverses a real historical person's
gender identity. This is maximally clean: a true one-word minimal pair, differing by exactly one
Hebrew feminine-marking consonant, with the possessive suffix held fixed on both sides.

Same method as cases 3/4 (gpt-oss-20B is not practically inspectable in this environment's memory
budget despite nominally being open-weight -- a 20B model exceeds this project's established local
compute envelope -- so this follows the same "test on the two project-standard open models" method):

  H0: does either open-weight model, generating fresh from the real article, also make this error
      (or avoid the word/fact entirely, as cases 3 and 4 both did)?
  H1: teacher-forced minimal pair, in the real article's context, using the model's own real
      generated prefix up to the point of divergence.
  H2: zero-context control -- a generic analog sentence with no article content, to check whether
      the feminine-marked error form has any baseline competitiveness at all.
  H3: logit-lens trace at the point of divergence (shared first token differs here from cases 3/4 --
      checked directly, not assumed).
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
    "במחנה, חלומות על אוכל הן היו יושבות במחנה, נשים רעבות, ומעלות זיכרונות על אוכל, להתגרות "
    "ברעב, אולי ככה יימצא להן מעט שובע \"בלילה הראשון ראה האדם הראשון שמש שוקעה במערב וחושך בא "
    "לעולם. אמר זהו הוא המוות, שכב כל הלילה ובכה על האדמה, כל הלילה ולא ישן. בבוקר ראה ועולה "
    "הינה. שמש עולה זה סדר העולם\". ככה, באותיות מהוססות, רועדות בשפה חדשה, גיששה איראן ברכה "
    "(מושקוביץ) לוי את דרכה לעברית. על דפים מצהיבים שהזמן כירסם בהם מילים מהונגרית מתורגמות "
    "לעברית, כמו שלימדו אותה בפעולות תנועת הנוער הציוני לפני שהתהפכו סדרי עולם, שבו רק הבוקר "
    "והלילה המשיכו בשלהם. לא רק שפה חדשה מצאה איראן בנוער הציוני, שם גם הכירה את בעלה גיארג "
    "מתיאש לוי ושם גם ניתנו לשניהם שמות עבריים. והיה מתיאש לאריה ואיראן לברכה. \"מסכנה אמא\", "
    "אומרת לי יהודית דקל, הצעירה מבין שני ילדיהם, \"נתנו לה שם עם ה־כ הזו באמצע שעד יומה "
    "האחרונה לא הצליחה להגיד אותו כמו שצריך.\" איראן ברכה נולדה בקלוז' שבטרנסילבניה. שמחה ורוגע "
    "יודעות לספר התמונות שנשתמרו באלבום מהימים שלפני המלחמה. אישה צעירה ומחייכת שגם אחרי "
    "נישואיה המשיכה לעבוד כרואת חשבון. ב־1942 נולד לבני הזוג בנם הבכור ושנתיים אחרי זה, ב־44', "
    "שבועיים אחרי כניסת הנאצים לטרנסילבניה, נולדה הבת. בטרנסילבניה התחיל הגירוש, בודפשט עוד "
    "היתה חופשית ובני המשפחה ברחו אל העיר הגדולה עם ניירות מזויפים שהכין להם השרטט במפעל שבו "
    "אריה, מהנדס מכונות, עבד. הם הורידו את הטלאי והתיישבו בקרון, אבא, אמא ושני תינוקות, כשנכנס "
    "פנימה חבר בצלב החץ, תנועה הונגרית פרו־נאצית ואנטישמית גדולה. האיש דרש מאדון לוי שיתלווה "
    "אליו החוצה. \"אבא פחד, אבל האיש התעקש ולא היתה ברירה. התברר שזה היה בחור יהודי שהסתנן "
    "לשורות הארגון\". יהודה, פיצי לוי, הוא האיש שזיהה את המשפחה המתחזה והזהיר את אריה שכבר "
    "בתחנת הרכבת הקרובה יעלו עליהם. עברו שנים עד שבני המשפחה פגשו את המציל שלהם. נפגשו באיזה "
    "כינוס של הנוער הציוני. הוא היה אז כבר אב שכול. בבודפשט התעוררה בעיה. בניירות המזויפים בני "
    "המשפחה היו רשומים כבני העיר, ככה שהרשמה לחדר במלון היתה מעוררת חשד. הם הצטרפו לקבוצה של "
    "משפחות יהודיות שחיכתה להיקרא אל רכבת שתוביל אותם אל החופש. למרות הסיכומים עם קסטנר הרכבת "
    "שיצאה מבודפשט ב־30 ביוני 1944 והיתה אמורה להגיע לארץ ניטרלית, הגיעה בפועל למחנה "
    "ברגן־בלזן, שם חיו נוסעיה עד חודש דצמבר, שם נולדו תינוקות ושם, על אותה המחברת שבה למדה "
    "עברית, נולדה מחברת המתכונים של ברכה. \"אמא לא בישלה לפני המלחמה\", אומרת יהודית, \"ובגלל "
    "האופטימיות הגדולה שלה, היה לה ברור שאחרי שהכל ייגמר היא תצטרך לדעת לבשל\". המחברת וזרעי "
    "קימל היו חלק מצרור החפצים שהגיעו עם ברכה למחנה. בספל הזה הרתיחה ברכה מים עם קימל והיתה "
    "משוכנעת שכוחם של הזרעים הוא שהעניק לה חלב להמשיך להניק את יהודית. קימל או כוח אחר, לברכה "
    "היה מספיק חלב בשביל יהודית ובשביל ילד חולה של משפחה אחרת. \"היום הוא רופא בשווייץ\", "
    "אומרת יהודית. אריה וברכה הלכו לעולמם. אריה נפטר כשהוא בן 78, ברכה בגיל 84. בבית שהיה שלהם "
    "גרה עכשיו יהודית. כשברכה הגיעה לגיל 80 המשפחה חשבה לקחת אותה לטיול שורשים בטרנסילבניה. "
    "ברכה אמרה שיש לה זיכרונות יותר טובים מפאריס, שבה חיה המשפחה שלוש שנים בשליחות. ברכה ואריה "
    "לא חזרו לטרניסלבניה מעולם. לבודפשט הם חזרו פעם אחת לביקור בנות דודה של אריה. היא יצאה אל "
    "העיר אבל הוא סירב לעזוב את חדר המלון. אמר שהוא לא מסוגל לראות הונגרים."
)

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# gpt-oss-20B's own real generated prefix, up to the exact point of divergence.
REAL_PREFIX = (
    "איראן ברכה נולדה בקלוז', טרנסילבניה, בשנת 1910, והפכה לאחת מהנשים שהשאירו חותם על "
    "ההיסטוריה של יהדות אירופה. היא פגשה את גיארג מתיאש לוי, שהפך"
)
CORRECT_CONT = " לבעלה"    # correct: "to her husband" (masc. base בעל + fem. possessive suffix)
ERROR_CONT = " לבעלתה"      # the real error: "to her wife" (fem. base בעלת + fem. possessive suffix)

ZERO_CONTEXT_PREFIX = "היא פגשה את דני, שהפך"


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
        has_error = "בעלתה" in gen
        has_correct = "בעלה" in gen and "בעלתה" not in gen
        print(f"contains error (בעלתה, 'her wife'): {has_error}  |  "
              f"contains correct (בעלה, 'her husband', no error): {has_correct}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced minimal pair, in article context ---")
        lp_correct = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT, device)
        lp_error = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT, device)
        print(f"  'לבעלה' (correct, 'her husband') logprob={lp_correct:.3f}")
        print(f"  'לבעלתה' (error, 'her wife')      logprob={lp_error:.3f}")
        print(f"  diff (correct-error) = {lp_correct - lp_error:+.3f}  -> "
              f"{'CORRECT preferred' if lp_correct > lp_error else 'ERROR preferred (reproduces the confusion)'}\n")

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, CORRECT_CONT, device)
        lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT, device)
        print(f"  (no article) correct logprob={lp_correct_zero:.3f}  error logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'correct wins context-free' if lp_correct_zero > lp_error_zero else 'error wins even with NO article content'}\n")

        print("--- H3: logit-lens trace at the point of divergence ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT, ERROR_CONT, device)

        del model
        import gc
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
