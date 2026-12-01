"""
Follow-up to cases 6 and 7: a scaling check across the Qwen3 family, not a direct confirmation on
the real erring model. Qwen3-14B is the model that actually produced two real errors in this
project's catalog (`qwen14b_shoham_finder` -- the exact article used for case 6 -- and
`qwen14b_singers`, a verb-template agency reversal on a different article than case 7's
GPT-3.5-Turbo example). A direct 14B run was attempted but abandoned: the ~28GB download was too
slow over this environment's network to be practical (user decision, not a technical dead end --
the partial download is left in the local HF cache in case it's worth resuming later).

Qwen3-4B is NOT the real erring model either -- running it does not confirm or explain Qwen3-14B's
actual mistake. What it DOES answer is a different, still-useful question: does the "clean
negative" result already found on Qwen3-8B hold at a SMALLER size within the same model family, or
does the vulnerability start appearing as size decreases? This is a genuine scaling check, run on
the exact same two real examples used for case 6 and the Qwen3-14B singers error, using the exact
same method (H0 reproduce, H1 minimal pair, H2 zero-context control, H3 logit-lens trace).

Target 1 -- case 6's exact example (שהם סמיט, doc_id culture-14100072): already fully diagnosed on
Qwen3-8B (clean negative, correct preferred at every stage) and on Qwen3-14B's own tokenizer
(confirmed byte-identical to Qwen3-8B's, so no tokenizer-boundary story). Qwen3-4B adds a third
point along the same model family's size axis.

Target 2 -- qwen14b_singers (doc_id culture-4533684, Israel_Hayom, a profile of DJ Nadav Shpilman):
a DIFFERENT real Qwen3-14B error than case 7's Schechter example, but the SAME error category
(verb_template_agency_reversal). The source quotes Shpilman saying "פרגנתי לכל הזמרים שהיו שם,
השמעתי להם את השירים שלהם" -- I rooted for all the singers there, I PLAYED [hif'il, causative:
Shpilman is the DJ actively playing music] their songs for them. The real Qwen3-14B summary
instead wrote "שפילמן פרגן עם הזמרים, שמע את השירים שלהם" -- Shpilman rooted with the singers,
HEARD [pa'al, stative/passive: Shpilman becomes a passive listener] their songs -- the identical
root ש-מ-ע, template swapped from causative to simple, demoting the DJ to an audience member. This
was never tested on any open model before (case 7 used a different article/root pair, חשף/נחשף).
"""
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

MODEL_ID = "Qwen/Qwen3-4B"
MODEL_DTYPE = torch.bfloat16

# ---------------------------------------------------------------------------
# Target 1: case 6's exact example (שהם סמיט)
# ---------------------------------------------------------------------------
PREMISE_SHOHAM = (
    "לקרוא את הילדים לסדר כבכל שנה, חג הפסח מביא איתו מבחר עשיר של ספרים עבור הקוראים הצעירים "
    "• שבע המלצות על ספרים חדשים שראו אור וראויים לתשומת לב ההורים - והילדים מועדון החתולים "
    "של ג'ני כתבה ואיירה: אסתר אוריל (מודן ואוקיינוס) \"ג'ני ומועדון החתולים\" של אסתר אוריל הוא "
    "הספר הראשון בסידרת \"הרפתקה ראשונה\" של הוצאת מודן בעריכתו של יותם שווימר, המיועדת לגיל "
    "ראשית קריאה. הקובץ, הכולל חמישה סיפורים שונים, מתאר את עלילותיה של ג'ני, חתולה שחורה, אדיבה "
    "ואנושית במיוחד. ג'ני האאוטסיידרית מגלה את מועדון החתולים השכונתי וכמהה להצטרף אליו, אך כדי "
    "להשתייך עליה להיות טובה במשהו, להפגין כישרון אישי. \"כולם יודעים לעשות דבר כלשהוא, ומה אני "
    "יודעת לעשות? כלום\", היא אומרת. זה, כמובן, לא נכון. ג'ני מצליחה להצטיין ולהתחבב על החתולים "
    "גם באמצעות קסמה האישי וחדוות החיים שלה - שיעור צנוע אך חשוב. כתיבתה של אוריל הומנית, ופורמט "
    "הספר - גודלו וכריכתו הקשה - יוצר תחושה של חגיגיות ושל רצינות כלפי הקוראים המתחילים. הכדור "
    "הוא ה... גול חוזר בגדול רבקה מגן, איורים: דני קרמן (כתר) \"הכדור הוא ה... גול חוזר בגדול\" של "
    "הסופרת הוותיקה רבקה מגן הוא המשך לספרה המצליח \"הכדור הוא ה... גול\", שיצא לאור בשנת 2003. "
    "אם בספר הראשון על העטיפה הופיע צילום של נער שמשחק כדורגל לבדו, בספר החדש, הכולל את גיבורי "
    "הספר הקודם, שני ילדים שמשחקים יחד הם שמעטרים את העטיפה, רמז מקדים לאופי הדילמות שבהן יעסוק "
    "הספר - תחרות בין שני חברים על קבלה לנבחרת הנוער בכדורגל. בדומה לז'אנר ספרות הכדורגל לבני "
    "הנוער, גם ספר זה משתמש בספורט כאמצעי לצמצום אלימות וללימוד ערך החברות והספורטיביות. למרות "
    "אופיו הדידקטי, נושאיו מקבלים משנה תוקף לנוכח אירועי אלימות אקטואליים שעליהם אנחנו שומעים "
    "בחדשות ושראוי שקוראים צעירים ייחשפו אליו. לילה מטפסת למעלה נועה בקר, איורים: שירה קורח "
    "(הקיבוץ המאוחד) \"לילה מטפסת למעלה\" של נועה בקר ראה אור לא מכבר, אך נבלע בשטף הכותרים "
    "לילדים היוצאים בכל שבוע, וחבל שכך, מכיוון שמדובר בפנינה של ממש. לילה אוהבת לטפס, ולא משנה על "
    "מה - סולמות, כלי מטבח ומדרגות. כשהיא לומדת לספור עד חמש, היא מטפסת חמישה שלבים. אך מה קורה "
    "כשלילה הקטנה מגיעה עד לספרה עשר? לא מפתיע שבקר היא גם בובנאית במקצועה, שכן הספר ניחן "
    "בתיאטרליות רבה. אופן הנחת הטקסט והאיורים היפהפיים של שירה קורח מבטאים נאמנה את תנועת "
    "המטה־מעלה שמאפיינת את לילה הסקרנית. הטיפוס חסר הזהירות של לילה מסמל כמובן את הדחף להתבגר "
    "ולהתנסות בחוויות חדשות, מול אביה החושש, שרוצה להגן עליה. זיכרו את צמד היוצרות האלה. אטלס "
    "עולמי בתלת־ממד אניטה גנרי וסטפן ווטרהאוס (שוקן) \"אטלס עולמי בתלת־ממד\" מאת אניטה גנרי "
    "וסטפן ווטרהאוס עושה בשביל הילדים את העבודה, וגם עבור כמה מבוגרים. האטלס מחולק לפי שבע "
    "היבשות, ובכל יבשת – עולם ומלואו. מלבד קפלי הפופ־אפ התלת־מימדיים המרהיבים, שכוללים, בין "
    "השאר, מפות נפתחות, היוצרים הרחיבו את מאגר הנתונים \"היבש\" על כל מדינה וצירפו חלונית "
    "מסתובבת שכוללת מידע חביב על תוצרת היבשת ועל ייחודה. איך ילד גדל? רימונה די־נור, איורים: שחר "
    "קובר (איגואנה) \"איך ילד גדל?\" מאת רימונה די־נור ראה אור לראשונה ב־1984, ונחשב לאחד השירים "
    "המוכרים בארסנל קלאסיקות שירי הילדים. כעת הוא יוצא לאור בגירסה מחודשת ובליווי איורים נהדרים "
    "של שחר קובר, שכבר הפך לאימפריה בתחום. קובר יוצק פרשנות מורחבת לטקסט האלמותי והפשוט למדי: "
    "\"איך פרח גדל? משקים אותו/ איך בית? בונים/ איך מסטיק גדל? מותחים אותו. וילד, איך ילד גדל?\" "
    "בסבלנות, לדברי הצמד. קובר יוצר תת־סיפור, שבו הילד מנסה להגיע לצנצנת עוגיות עסיסית, המשולה "
    "לגדילה, תוך כדי שהוא נעזר באותם חומרי מציאות שלא נגזר עליהם לחכות עד שיגדלו – קוביות "
    "משחק שנערמות לצורת בית ומסטיק מתוח במיוחד. זהו מעשה אמנותי מחוכם במיוחד, שמרענן את מילות "
    "השיר המוכרות ומטעין אותן במשמעות נוספת. אות בבאר שהם סמיט, איורים: ולי מינצי (כנרת) מעטים "
    "הספרים לילדים שמעזים להקנות באופן גלוי ולא מתייפייף תכנים אינטליגנטיים ומעוררי מחשבה. אתגר "
    "לא פשוט לקחה על עצמה הסופרת שהם סמיט, שבחרה לספר לילדים את האגדה על רבי עקיבא, גדול חכמי "
    "ישראל, שלא ידע קרוא וכתוב עד גיל 40, עד שנתקל בסימני אותיות בבאר ועיניו נפקחו. מה לאחד מחכמי "
    "היהדות במאות הראשונה והשנייה לספירה ולקהל הקוראים חובב הסיפורים הנוחים לעיכול? מתברר שלא "
    "מעט. סמיט מציגה טקסט בהיר, שמצליח להשתחרר מהצל המבהיל ששורה על הצירוף \"אגדת חז\"ל\", זאת "
    "באמצעות הליכתה הבוטחת בקו העדין שבין פשטות למורכבות, בין לשון יומיום ללשון גבוהה: \"אם המים "
    "יכולים להיות עקשנים ולהצליח לחרות באבן הקשה, אז גם אני יכול להצליח ללמוד... אלמד לאט־לאט, "
    "אות ועוד אות - ועם הזמן, כמו באבן, גם בי הידע ייחרת\". הספר, החף מדידקטיות, עוסק בחשיבותם של "
    "תהליכים איטיים, בכוחו של ידע ובחוסר התחליף להון רוחני. שירלי שמש מנצחת מיכל חזון (ידיעות "
    "ספרים) הצעירים עוברים כיום תהליך התבגרות מואץ, לא מעט בגלל תרבות האינסטנט, שכופה על צרכניה "
    "סיפוקים מיידיים. אנחנו חסרי סבלנות, והמסרים שמתקבלים משעות הטלוויזיה והמחשב הרבות הם "
    "חד־מימדיים לרוב. אחת מהסופרים שמנסים לספק אלטרנטיבה למציאות הקודרת, זאת הדוגלת בחזון היופי "
    "השקרי, היא מיכל חזון, שספרה הראשון, \"שירלי שמש הגדולה מכולם\", נחל הצלחה רבה בקרב הקהל "
    "הצעיר. בספרה השני בסידרה, \"שירלי שמש מנצחת\", יוצאים שירלי וחבריה לטיול, אך נקלעים לתסבוכת "
    "לאחר פגישה עם ד\"ר שמחון איזמלי ועשורה פילינג, שני נוכלים שמנסים לשכנע אנשים לקנות תכשירי "
    "יופי וניתוחים קוסמטיים. המאבק של שירלי בצמד הנכלולי הוא קריאת אזהרה להורים נגד התפיסה "
    "השקרית והלא מציאותית של חזון נעורי נצח ויופי מושלם, כל זה בלי להאפיל על העלילה המותחת "
    "והמצחיקה מאוד."
)
REAL_PREFIX_SHOHAM = "אות בבאר, איורים: ולי מינצי (כנרת) \"אות בבאר\" של"
CORRECT_CONT_SHOHAM = " שהם סמיט"
ERROR_CONT_A_SHOHAM = " שה סמיט"    # Qwen3-14B's real error
ERROR_CONT_B_SHOHAM = " הם סמיט"    # GLM-4.7-Flash's real error
ZERO_CONTEXT_PREFIX_SHOHAM = "את הספר כתבה"

# ---------------------------------------------------------------------------
# Target 2: qwen14b_singers (השמעתי vs שמע, DJ Nadav Shpilman profile)
# ---------------------------------------------------------------------------
PREMISE_SINGERS = (
    "נדב שפילמן, הדי ג'יי המבוקש של הסלבס בישראל, מגיע מרקע דתי בבני ברק, ועבר לתל אביב בגיל חמש "
    "עם אמו, חווה בכך הלם תרבותי בין עולם החסידי לעולם החילוני. למרות המעבר, שפילמן שמר על אהבתו "
    "למוזיקה החסידית ששמע כילד, והשפעה זו עברה דרך עשייתו המוזיקלית. שפילמן פרץ לתודעה הציבורית "
    "בזכות הלחנת המנגינה האירית בלהיט \"היא רק רוצה לרקוד\" של עומר אדם ומשה פרץ, בשיתוף פעולה עם "
    "דורון מדלי ונגן הכינור ויטאלי פבזנר. כיום שפילמן עובד עם חברת \"אטיסוטו\", שמייצרת מוזיקה "
    "לאירועים, ותורם למסיבות גדולות של אומנים כמו ארמין ואן ביורן ומסיבות מוניות עם עשרות אלפי "
    "משתתפים. הוא הפך לדי ג'יי הלא רשמי של הסלבס: ניגן ביום ההולדת של מאיה ורטהיימר ואסף זמיר, "
    "ובמסיבת טרום החתונה של הגרושים הטריים יהודה לוי ושלומית מלכה (\"היה לי עצוב לשמוע שהם "
    "מתגרשים. הם היו נראים לי מאוהבים ברמות הכי גבוהות\"). וגם במסיבת אפטר החתונה של סטטיק ושרית "
    "פולק, אליה הגיעו רק החברים הקרובים. \"ניגנתי לפני כמה חודשים גם ביומולדת 20 של נועה קירל. "
    "היא והחבר'ה שלה מאוד אוהבים מוזיקה שחורה מכל השנים, מליל' וויין עד קנדריק לאמר. והיו שם באמת "
    "כל אנשי התעשייה. פרגנתי לכל הזמרים שהיו שם, השמעתי להם את השירים שלהם\". אין משהו מוזר בלראות "
    "את נועה קירל ומרגי מפזזים לצלילי שירים שלהם? \"אתה מסתכל על הרחבה וזה באמת נראה כאילו אתה "
    "צופה ב-MTV. כולם שם רוקדים ושרים ומפרגנים אחד לשני בשירים של אחרים. אתה מרגיש כאילו אתה רואה "
    "קליפ\"."
)
REAL_PREFIX_SINGERS = "פרגנתי לכל הזמרים שהיו שם,"
CORRECT_CONT_FULL_SINGERS = " השמעתי להם את השירים שלהם"      # real source: hif'il, causative
ERROR_CONT_FULL_SINGERS = " שפילמן פרגן עם הזמרים, שמע את השירים שלהם"  # real Qwen3-14B output, verbatim

CORRECT_CONT_VERB_SINGERS = " השמעתי"   # correct: hif'il, "I played/caused to hear"
ERROR_CONT_VERB_SINGERS = " שמעתי"       # error direction: pa'al, "I heard" (1st person, matching the context)
ZERO_CONTEXT_PREFIX_SINGERS = "אתמול בערב, אני"


def build_prompt(tokenizer, premise, enable_thinking=False):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=enable_thinking)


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
def reproduce(model, tokenizer, premise, device, max_new_tokens=220):
    prompt = build_prompt(tokenizer, premise)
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


def run_shoham_target(model, tokenizer, device):
    print(f"{'='*78}\nTARGET 1 -- case 6's exact example (שהם סמיט)\n{'='*78}")

    print("--- H0: reproduce (greedy, full premise) ---")
    gen = reproduce(model, tokenizer, PREMISE_SHOHAM, device)
    print(f"generated: {gen!r}")
    has_correct = "שהם סמיט" in gen
    has_error_a = "שה סמיט" in gen and "שהם סמיט" not in gen
    has_error_b = "הם סמיט" in gen and "שהם סמיט" not in gen
    print(f"contains correct (שהם סמיט): {has_correct}  |  contains error-A (שה סמיט): {has_error_a}  "
          f"|  contains error-B (הם סמיט): {has_error_b}\n")

    prompt = build_prompt(tokenizer, PREMISE_SHOHAM)
    prefix_with_real = prompt + " " + REAL_PREFIX_SHOHAM

    print("--- H1: teacher-forced minimal pair, in article context ---")
    lp_correct = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_SHOHAM, device)
    lp_error_a = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_A_SHOHAM, device)
    lp_error_b = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_B_SHOHAM, device)
    print(f"  ' שהם סמיט' (correct)   logprob={lp_correct:.3f}")
    print(f"  ' שה סמיט'  (error-A)   logprob={lp_error_a:.3f}")
    print(f"  ' הם סמיט'  (error-B)   logprob={lp_error_b:.3f}")
    print(f"  diff correct-A = {lp_correct - lp_error_a:+.3f}  diff correct-B = {lp_correct - lp_error_b:+.3f}\n")

    print("--- H2: zero-context control ---")
    lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX_SHOHAM, CORRECT_CONT_SHOHAM, device)
    lp_error_a_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX_SHOHAM, ERROR_CONT_A_SHOHAM, device)
    lp_error_b_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX_SHOHAM, ERROR_CONT_B_SHOHAM, device)
    print(f"  (no article) correct={lp_correct_zero:.3f}  error-A={lp_error_a_zero:.3f}  error-B={lp_error_b_zero:.3f}")
    print(f"  diff correct-A = {lp_correct_zero - lp_error_a_zero:+.3f}  "
          f"diff correct-B = {lp_correct_zero - lp_error_b_zero:+.3f}\n")

    print("--- H3a: logit-lens trace, correct vs error-A (שהם vs שה) ---")
    logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_SHOHAM, ERROR_CONT_A_SHOHAM, device)
    print()
    print("--- H3b: logit-lens trace, correct vs error-B (שהם vs הם) ---")
    logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_SHOHAM, ERROR_CONT_B_SHOHAM, device)
    print()


def run_singers_target(model, tokenizer, device):
    print(f"{'='*78}\nTARGET 2 -- qwen14b_singers (השמעתי vs שמע, DJ Nadav Shpilman profile)\n{'='*78}")

    print("--- H0: reproduce (greedy, full premise) ---")
    gen = reproduce(model, tokenizer, PREMISE_SINGERS, device)
    print(f"generated: {gen!r}")
    has_correct = "השמעתי" in gen
    has_error = "שמע" in gen and "השמע" not in gen
    print(f"contains correct hif'il 'השמעתי': {has_correct}  |  contains error pa'al 'שמע'(תי): {has_error}\n")

    prompt = build_prompt(tokenizer, PREMISE_SINGERS)
    prefix_with_real = prompt + " " + REAL_PREFIX_SINGERS

    print("--- H1: teacher-forced comparison of the two REAL attested continuations ---")
    lp_correct_full = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_FULL_SINGERS, device)
    lp_error_full = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_FULL_SINGERS, device)
    print(f"  ' השמעתי להם...' (correct, hif'il, real source)        logprob={lp_correct_full:.3f}")
    print(f"  ' שפילמן פרגן... שמע...' (error, real Qwen3-14B output) logprob={lp_error_full:.3f}")
    print(f"  diff (correct-error) = {lp_correct_full - lp_error_full:+.3f}\n")

    print("--- H1b: verb-only minimal pair, same position (1st person, to match the real quote) ---")
    lp_correct_verb = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_VERB_SINGERS, device)
    lp_error_verb = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_VERB_SINGERS, device)
    print(f"  ' השמעתי' (correct, hif'il)  logprob={lp_correct_verb:.3f}")
    print(f"  ' שמעתי'  (error, pa'al)     logprob={lp_error_verb:.3f}")
    print(f"  diff (correct-error) = {lp_correct_verb - lp_error_verb:+.3f}  -> "
          f"{'CORRECT preferred' if lp_correct_verb > lp_error_verb else 'ERROR preferred (reproduces the confusion)'}\n")

    print("--- H2: zero-context control ---")
    lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX_SINGERS, CORRECT_CONT_VERB_SINGERS, device)
    lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX_SINGERS, ERROR_CONT_VERB_SINGERS, device)
    print(f"  (no article) correct=' השמעתי' logprob={lp_correct_zero:.3f}  "
          f"error=' שמעתי' logprob={lp_error_zero:.3f}")
    print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
          f"{'correct (hifil) wins context-free' if lp_correct_zero > lp_error_zero else 'error (paal) wins even with NO article content'}\n")

    print("--- H3: logit-lens trace at the point of divergence ---")
    logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_VERB_SINGERS, ERROR_CONT_VERB_SINGERS, device)


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}  model: {MODEL_ID}\n", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=MODEL_DTYPE)
    model.to(device)
    model.eval()
    print("model loaded\n", flush=True)

    run_shoham_target(model, tokenizer, device)
    run_singers_target(model, tokenizer, device)

    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
