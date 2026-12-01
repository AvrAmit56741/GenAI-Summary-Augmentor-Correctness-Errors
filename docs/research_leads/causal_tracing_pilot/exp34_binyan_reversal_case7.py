"""
Case 7: verb_template_agency_reversal -- closes the sixth of seven gaps from the
Hebrew-morphology-category inventory in ../README.md (`verb_template_agency_reversal`, n=2 real
examples, never causally traced). Only `morphological_connective_confusion` (n=1) remains after
this.

THE REAL ERROR (GPT-3.5-Turbo, doc_id celebrities-7916308, Israel_Hayom, found in
thesisdatasets/error_finder/finder_20250729_214949_10_25_gpt3.5_summaries_gemini_finder.json,
index 10): the source says "שכטר חשף את ישבנו בפני קהל של 20,000 בני נוער בהופעה" -- Schechter
EXPOSED his backside (חשף, root ח-ש-ף, בניין פָּעַל/paal -- active voice: he is the agent). The
generated summary instead says "עפר שכטר נחשף בפרובוקציה... ונחקר במשטרה" -- Schechter WAS EXPOSED
(נחשף, same root, בניין נפעל/nifal -- passive/reflexive voice: he is the patient, not the agent).
The root is held perfectly fixed; only the בניין (verb template) changes, and that alone reverses
who did what to whom -- Schechter goes from provocateur to victim. The dataset's own error-finder
LLM flagged this explicitly as something English marks syntactically (he exposed vs. he was
exposed) but Hebrew marks by changing the verb's internal template -- i.e. genuinely
morphology-internal, not just a word-choice error, and with no clean concatenative-language analog.

This is the project's first *binyan* (verb-template) case, distinct from case 3's root-confusion
(different roots, same template) and cases 2/5's gender-suffix cases -- here the agent/patient
relationship itself flips while the root is identical.

  H0: does either open-weight model, generating fresh from the real article, also flip Schechter's
      agency (or avoid committing to either voice, as in several earlier cases)?
  H1: teacher-forced comparison of the two real attested continuations (correct active vs. the
      real erroneous passive), in the article's context.
  H1b: a cleaner, verb-only minimal pair at the same position -- just " חשף" (correct, active) vs.
      " נחשף" (error, passive), holding everything else fixed.
  H2: zero-context control -- a generic "in the incident, the guy ___" sentence with no article
      content, to check whether the passive בניין has any baseline frequency advantage.
  H3: logit-lens trace at the point of divergence for the verb-only minimal pair.
"""
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
    "לא רק \"רוי בוי\": כוכבי הילדים שהתבלבלו\n\n"
    "עפר שכטר, מיכל הקטנה, יובל המבולבל, ג'סיקה בייל ועוד נקלעו לשערוריות בעודם נחשבים לכוכבים "
    "אצל הדור הצעיר • נא להתנהג בהתאם\n\n"
    "הרשת סוערת בעקבות חשיפת הסרטון הישן של כוכב הילדים \"רוי בוי\" - רועי עוז, בו הוא שואל את "
    "ילדיו \"מי רוצה להאכיל בדואי\". התנהגותו השנויה במחלוקת של מי שמוכר את עצמו כמודל לחיקוי "
    "לילדים, הציפה שוב את הדיון בפער שיש לפעמים בין התדמית המסחרית שמוכרת ומוכרת, לבין החיים "
    "האמיתיים של אותם הכוכבים, פער שלפעמים מוביל לנזק של ממש להם ולמעריצים כאחד. אבל \"רוי בוי\" "
    "הוא לא כוכב הילדים היחיד שהסתבך במהלך השנים - קבלו את רשימת הכוכבים השערורייתיים:\n\n"
    "\"רוי בוי\"\n\n\"רוי בוי\" // צילום: דני מרון\n\n"
    "כוכב הילדים \"רוי בוי\" (רועי עוז) עורר סערה ברשת, כשסרטון שלו נוסע עם ילדיו באוטו ומעודד "
    "אותם להאכיל ילדים בדואים בעוגיות הופץ ברשת. הסרטון אומנם צולם לפני חמש שנים, אך מצא את דרכו "
    "לרשתות החברתיות בסוף השבוע האחרון והצליח לעורר סערה ברשת ומחוצה לה על תוכנה הגזעני והמשפיל, "
    "כולל דרישה לפתיחה בחקירה משטרתית. לאחר הסערה והמתקפה עליו, עוז העלה פוסט התנצלות: \"בשעות "
    "האחרונות מתרוצץ ברשת סרטון מטיול משפחתי פרטי מלפני חמש שנים, אני רוצה להביע את צערי העמוק על "
    "הדברים הנאמרים בו, הם אינם ראויים להיאמר. זו לא דרכי לחנך כך את ילדיי וזו לא הדרך לחנך אף "
    "ילד אחר. דרכי היא דרך של אהבת אדם ובדרך זו אמשיך ללכת\".\n\n"
    "ב-2016 שמו של עוז עלה לכותרות, לאחר שדווח כי איים באקדח על נערים שהרעישו מחוץ לביתו. חקירת "
    "המשטרה העלתה כי לא נשא נשק ובסופו של דבר הוא אף הגיש תביעה נגדית נגד הנערים.\n\n"
    "• נצפה בהפגנה: \"רוי בוי\" על סוס\n\n• \"רוי בוי\" הוא שצילם את הסרטון הגזעני\n\n"
    "טל מוסרי\n\nטל מוסרי // צילום: אריק סולטן\n\n"
    "כוכב הילדים האהוב טל מוסרי הצליח לגרום ללא פחות מרעידת אדמה בעולם הילדים המתקתק והתמים, "
    "כשבמאי 2015 הכריז באינסטגרם שלו שהוא מסיים את דרכו בערוץ הילדים לאחר 18 שנים כמנחה. כשהתברר "
    "שהסיבה הייתה מעבר לערוץ ניקלודיאון, מוסרי זכה לכינוי \"בוגד\" והרשת הוצפה בשלל פוסטים, ממים "
    "ותגובות מטרילות על המעבר, כולל קבוצת פייסבוק בשם \"נפגעי טל מוסרי\" שנפתחה.\n\n"
    "• צפו: נחשף הקשר בין טל מוסרי לאורטל עמר\n\n"
    "מיכל הקטנה ומיקי מוכתר\n\nמיכל הקטנה, מיקי מוכתר // צילום: רפי דלויה\n\n"
    "שתי כוכבות הילדים האהובות, מיכל הקטנה ומיקי מוכתר, הצליחו להרגיז לא מעט מעריצים (והורים) "
    "בינואר השנה, כשהתגלה ששיער שכביכול גזרו ותרמו לטובת קמפיין \"צמה של עוצמה\" בשיתוף עמותת "
    "זכרון מנחם ופנטן כלל לא היה שלהן. השתיים הצטלמו כשהן אוחזות בצמה שכביכול נגזזה ממחלפותיהן, "
    "אך בהמשך נחשף ה\"בלוף התקשורתי\", כשעלו להופיע עם שיערן המקורי. לאחר החשיפה אצלנו ב\"ישראל "
    "היום\", נמסר מטעם השתיים כי הנושא מאוד חשוב וקרוב לליבן והן הגיעו לאירוע ההשקה של הקמפיין "
    "במטרה להעלות את המודעות. את גזירת השיער האמיתית התחייבו לבצע עם סיום המופע שלהן \"מותק "
    "גיבורי החלומות\".\n\n• הלם: הכוכבות לא באמת תרמו שיער\n\n"
    "יובל המבולבל\n\nיובל שם טוב // צילום: יוסי זליגר\n\n"
    "כוכב הילדים האהוב יובל שם טוב, מצא את עצמו מככב בכותרות בנסיבות פליליות בשנת 2019, כששמו "
    "נקשר בפרשת סמים מתוקשרת. שם טוב הורשע בשימוש בקוקאין במסגרת הסדר טיעון, ונגזרו עליו מאסר על "
    "תנאי למשך שלושה חודשים, 2,500 שקל קנס ו-300 שעות לתועלת הציבור. בשלב הטיעונים לעונש ביקש שם "
    "טוב להתנצל ואמר: \"אני רק רוצה לנצל את הבמה הזו ולבקש סליחה מההורים שלי, מהאישה שלי, "
    "מהילדים שלי ומהקהל שאני מהווה בשבילו דוגמה. אני לוקח אחריות מלאה על כל מה שעשיתי\".\n\n"
    "• יובל המבולבל: \"אני רק מבקש להמשיך להופיע\"\n\n• צפו: יובל המבולבל מגיע אליכם "
    "הביתה\n\nעפר שכטר\n\nעפר שכטר // צילום: צ'ינו פפראצי\n\n"
    "למרות הלוק התמים, עפר שכטר נושא כבר שנים את כתר ה\"הילד הרע\", ומצליח למצוא את עצמו מככב "
    "בכותרות בשלל פרובוקציות. זו שכנראה תיזכר לו לתמיד, היא שערוריית הישבן החשוף מתחילת הקריירה "
    "שלו כמנחה בתוכנית הנוער \"אקזיט\" אי שם בשנת 2004. בתקרית המדוברת, שכטר חשף את ישבנו בפני "
    "קהל של 20,000 בני נוער בהופעה. האקט הפרובוקטיבי עורר זעם כה גדול, עד כי שכטר מצא עצמו נחקר "
    "באזהרה במשטרה ומשוחרר בערבות.\n\n"
    "ג'סיקה בייל\n\nג'סיקה בייל // צילום: רויטרס\n\n"
    "בשנת 2020 ג'סיקה בייל כיכבה בסדרה המצליחה \"הרקיע השביעי\", ולשם בערך גם הגיע הזעם של רבים "
    "כשזו הצטלמה בחזה חשוף למגזין \"גיר\" בהיותה בת 17. מפיקי הסדרה זעמו כל כך על הצילומים, עד "
    "שנקטו בהליכים משפטיים נגד המגזין. בייל התנצלה מאוחר יותר ואמרה כי הולכה שולל והתמונות "
    "שפורסמו היו שונות מאלו שהוסכם עליהן כשהייתה על הסט.\n\n"
    "ג'יימי לין ספירס\n\nג'יימי לין ספירס // צילום: רויטרס\n\n"
    "אחותה הצעירה של בריטני עמדה במרכזה של סערה תקשורתית וכמובן רכילותית, כשבשנת 2007 בהיותה בת "
    "16 בלבד נכנסה להיריון. ג'יימי לין ספירס כיכבה אז בסדרת הנוער של ניקלודיאון \"זואי 101\". היא "
    "לא שבה להופיע בסדרה, ובמשך שנים השמועות בתעשייה טענו שפוטרה בעקבות ההיריון. לפני כשנה ספירס "
    "ביקשה, לטענתה, לתקן עוול של שנים לתדמיתה, וחשפה כי השמועה על הפיטורים אינה נכונה וכי עזבה "
    "את הסדרה מכיוון שהחוזה שלה נגמר.\n\n"
    "ג'נט מקארדי\n\nג'נט מקארדי // צילוםף Getty Images\n\n"
    "ג'נט מקארדי מצאה עצמה מככבת בכותרות בשנת 2014, כשתמונות סלפי חושפניות שלה נפוצו ברשת. "
    "ג'נט כיכבה אז לצד אריאנה גרנדה בסדרת הנוער \"סאם וקאט\" בערוץ ניקלודיאון. הסדרה לא חודשה "
    "לעונה נוספת, ומקארדי אף לא הסתירה את זעמה הרב על הרשת ועל היחס הלא מקצועי כלפיה, כפי שטענה "
    "בציוצים שהעלתה. השחקנית החרימה את טקס פרסי הילדים שנערך באותה השנה וכתבה ברדיט: \"אני לא "
    "מודל לחיקוי, לא טוענת שאני כזאת, לא מנסה להיות מודל לחיקוי וגם לא רוצה. למרות כל החיוכים "
    "והלבבות, זה עולם שמלא בשליליות ושיפוטיות\".\n\n"
    "כשנשאלה לאחר ירידת הסדרה אם תמשיך לעבוד עם ניקלודיאון, השיבה כי עזבה את הסדרה כדי להמשיך "
    "בחייה. בכל הנוגע לטענות שהשמיעה נגד היחס של הרשת אליה סירבה להרחיב, אך רמזה כי היחס היה עוין "
    "ולא הוגן במיוחד לעומת זה שזכתה לו הקולגה לסדרה אריאנה גרנדה, שגם עמה היחסים היו טעונים.\n\n"
    "טיילור מומסן\n\nטיילור מומסן // צילום: Getty Images\n\n"
    "טיילור מומסן כיכבה בסדרה המצליחה \"אחת שיודעת\", אך דבר אחד שלא ידעה כנראה הוא איך להתנהג "
    "מחוץ לסט הצילומים. ב-2010 נודע כי השחקנית פוטרה מהסדרה: לפי הדיווחים, הפיטורים הגיעו בשל "
    "התנהגותה הפרועה, שכללה לבוש והתנהלות פרובוקטיביים במיוחד והתנהגות בלתי נסבלת על הסט. מומסן "
    "ייסדה את להקת הרוק פאנק The Pretty Reckless, מה שהוביל לטרנספורמציה שלה מילדה מתוקה לרוקרית "
    "עצבנית, וכלל טקסטים עצבניים, איפור כבד ולבוש פרובוקטיבי.\n\n"
    "טים גאן, מנטור הריאליטי \"פרויקט מסלול\", שלקח חלק בפרק אחד ב\"אחת שיודעת\", סיפר שהעבודה "
    "איתה על הסט הייתה סיוט וכי מדובר בדיווה עם התנהגות פאתטית ובלתי אפשרית לעבודה. מומסן עצמה "
    "גם יצאה נגד קולגות דוגמת מיילי סיירוס, כשאמרה בראיון שאין לה רצון להיות כמו סיירוס רודפת "
    "התהילה וכי היא עושה מוזיקה אמיתית."
)

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# The real article's own phrasing, up to the exact point of divergence (right before the verb).
REAL_PREFIX = "בתקרית המדוברת, שכטר"
CORRECT_CONT_FULL = " חשף את ישבנו בפני קהל של 20,000 בני נוער בהופעה"   # real source phrasing
ERROR_CONT_FULL = " נחשף בפרובוקציה כבר בתחילת קריירתו ונחקר במשטרה"      # real GPT-3.5 error, verbatim

CORRECT_CONT_VERB = " חשף"    # paal/active: "he exposed" -- Schechter is the agent
ERROR_CONT_VERB = " נחשף"     # nifal/passive: "he was exposed" -- Schechter is the patient

ZERO_CONTEXT_PREFIX = "בתקרית אחרת, הבחור"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


def probe_tokenization(tokenizer):
    print("--- vocabulary probe: binyan pair tokenization ---")
    for w in [" חשף", " נחשף", "חשף", "נחשף"]:
        ids = tokenizer(w, add_special_tokens=False).input_ids
        pieces = [tokenizer.decode([i]) for i in ids]
        print(f"  {w!r:10} -> {ids}  {pieces}")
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
def reproduce(model, tokenizer, premise, enable_thinking, device, max_new_tokens=250):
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
        has_correct = "חשף" in gen and "נחשף" not in gen
        has_error = "נחשף" in gen
        mentions_schechter = "שכטר" in gen
        print(f"contains correct active 'חשף' (no 'נחשף'): {has_correct}  |  "
              f"contains error passive 'נחשף': {has_error}  |  "
              f"mentions שכטר at all: {mentions_schechter}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced comparison of the two REAL attested continuations ---")
        lp_correct_full = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_FULL, device)
        lp_error_full = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_FULL, device)
        print(f"  ' חשף את ישבנו...' (correct, active, real source)        logprob={lp_correct_full:.3f}")
        print(f"  ' נחשף בפרובוקציה...' (error, passive, real GPT-3.5 output) logprob={lp_error_full:.3f}")
        print(f"  diff (correct-error) = {lp_correct_full - lp_error_full:+.3f}\n")

        print("--- H1b: cleaner verb-only minimal pair, same position ---")
        lp_correct_verb = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_VERB, device)
        lp_error_verb = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_VERB, device)
        print(f"  ' חשף'  (correct, paal/active)  logprob={lp_correct_verb:.3f}")
        print(f"  ' נחשף' (error, nifal/passive)  logprob={lp_error_verb:.3f}")
        print(f"  diff (correct-error) = {lp_correct_verb - lp_error_verb:+.3f}  -> "
              f"{'CORRECT preferred' if lp_correct_verb > lp_error_verb else 'ERROR preferred (reproduces the confusion)'}\n")

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, CORRECT_CONT_VERB, device)
        lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT_VERB, device)
        print(f"  (no article) correct='{CORRECT_CONT_VERB}' logprob={lp_correct_zero:.3f}  "
              f"error='{ERROR_CONT_VERB}' logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'correct (active) wins context-free' if lp_correct_zero > lp_error_zero else 'error (passive) wins even with NO article content'}\n")

        print("--- H3: logit-lens trace at the point of divergence (verb-only minimal pair) ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_VERB, ERROR_CONT_VERB, device)

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
