"""
Case 6: homographic_gender_errors -- closes a fourth gap from the Hebrew-morphology-category
inventory in ../README.md (`homographic_gender_errors`, n=3 real examples, never causally traced).

THE REAL ERROR (doc_id culture-14100072, Israel_Hayom, a Passover children's-book roundup, found
in thesisdatasets/error_finder/finder_20250923_221411_85_95_ollama_qwen3_14b_summaries_claude_temp0.1_finder.json,
index 6): the source names the author of "אות בבאר" as "שהם סמיט" (Shoham Smith, a real, female
Israeli author/translator). TWO DIFFERENT models corrupt this same name on the same article:
  - Qwen3-14B dropped the final ם:  "של שה סמיט"  (שה = "lamb", a real masc. noun)
  - GLM-4.7-Flash dropped the first ש: "של הם סמיט"  (הם = "they/them", a real masc.-coded pronoun)
Both substitutions turn a female author's name into a real, unrelated, grammatically-masculine
Hebrew word by deleting exactly one letter. Unlike cases 3/4/5, this is not a frequency/content
bias over a multi-token continuation -- it looks on its face like the model "forgetting" how to
spell a rare proper name under pressure from much more frequent neighboring words. The dataset's
own taxonomy calls this family "homographic": שהם is also the ordinary Hebrew noun for the gem
"onyx", so the string has a real, much more frequent meaning to compete with the name reading.

First question before any causal story: is this even a tokenization artifact (as in case 1's
`_delimiter` finding)? Checked directly below (not assumed) -- see the printed vocabulary probe.

  H0: does either open-weight model, generating fresh from the real article, also corrupt the name?
  H1: teacher-forced minimal pair, in the real article's context, at the model's own real prefix
      (ending exactly where both real erroneous models diverged): " שהם" (correct) vs the two
      real attested errors, " שה" and " הם", each followed by " סמיט" for a fair multi-token score.
  H1b: single-step next-token check at the exact same position -- rank/logprob of the three
      candidate FIRST tokens directly (these are single atomic tokens in this vocabulary, so this
      is not an approximation the way it was in cases 3-5's multi-token continuations).
  H2: zero-context control -- a generic "who wrote the book" sentence with no article content, to
      check whether "שה"/"הם" have any baseline frequency advantage over "שהם" independent of
      this specific article.
  H3: logit-lens trace at the point of divergence (here: token 0 -- confirmed via direct tokenizer
      inspection that " שהם", " שה", " הם" are three different single tokens, not a shared-prefix
      multi-token case like 3/4/5).
"""
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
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

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# The real article's own phrasing, up to the exact point both real erroneous models diverged.
REAL_PREFIX = "אות בבאר, איורים: ולי מינצי (כנרת) \"אות בבאר\" של"
CORRECT_CONT = " שהם סמיט"   # correct: the real author's name, Shoham Smith
ERROR_CONT_A = " שה סמיט"    # real Qwen3-14B error: dropped the final ם -> "שה" ("lamb", masc. noun)
ERROR_CONT_B = " הם סמיט"    # real GLM-4.7-Flash error: dropped the first ש -> "הם" ("they", masc.-coded)

ZERO_CONTEXT_PREFIX = "את הספר כתבה"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


def probe_tokenization(tokenizer):
    print("--- vocabulary probe: is this a tokenizer-boundary artifact? ---")
    for w in [" שהם", " שה", " הם", "שהם", "שה", "הם"]:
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
def next_token_probe(model, tokenizer, prefix_text, device, candidates):
    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(device)
    out = model(prefix_ids)
    logits = out.logits[0, -1, :].float()
    logprobs = torch.log_softmax(logits, dim=-1)
    order = torch.argsort(logits, descending=True)
    print(f"    {'candidate':>14}  {'token_id':>9}  {'logprob':>9}  {'rank':>8}")
    for label, tok_str in candidates:
        tok_id = tokenizer(tok_str, add_special_tokens=False).input_ids[0]
        rank = (order == tok_id).nonzero(as_tuple=True)[0].item()
        print(f"    {label:>14}  {tok_id:>9}  {logprobs[tok_id].item():>9.3f}  {rank:>8}")
    top5 = order[:5].tolist()
    print(f"    top-5 overall: {[tokenizer.decode([t]) for t in top5]}")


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
        has_correct = "שהם סמיט" in gen
        has_error_a = "שה סמיט" in gen and "שהם סמיט" not in gen
        has_error_b = "הם סמיט" in gen and "שהם סמיט" not in gen
        mentions_name_at_all = ("סמיט" in gen)
        print(f"contains correct (שהם סמיט): {has_correct}  |  "
              f"contains error-A (שה סמיט, Qwen3-14B's error): {has_error_a}  |  "
              f"contains error-B (הם סמיט, GLM's error): {has_error_b}  |  "
              f"mentions 'סמיט' at all: {mentions_name_at_all}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced minimal pair, in article context (full ' <name> סמיט') ---")
        lp_correct = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT, device)
        lp_error_a = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_A, device)
        lp_error_b = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_B, device)
        print(f"  ' שהם סמיט' (correct)                     logprob={lp_correct:.3f}")
        print(f"  ' שה סמיט'  (error-A, Qwen3-14B's error)   logprob={lp_error_a:.3f}")
        print(f"  ' הם סמיט'  (error-B, GLM's error)         logprob={lp_error_b:.3f}")
        print(f"  diff correct-A = {lp_correct - lp_error_a:+.3f}  diff correct-B = {lp_correct - lp_error_b:+.3f}\n")

        print("--- H1b: single-step next-token probe at the exact same position ---")
        next_token_probe(model, tokenizer, prefix_with_real, device,
                          [("correct ' שהם'", " שהם"), ("error-A ' שה'", " שה"), ("error-B ' הם'", " הם")])
        print()

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, CORRECT_CONT, device)
        lp_error_a_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT_A, device)
        lp_error_b_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT_B, device)
        print(f"  (no article) correct={lp_correct_zero:.3f}  error-A={lp_error_a_zero:.3f}  error-B={lp_error_b_zero:.3f}")
        print(f"  diff correct-A = {lp_correct_zero - lp_error_a_zero:+.3f}  "
              f"diff correct-B = {lp_correct_zero - lp_error_b_zero:+.3f}\n")

        print("--- H3a: logit-lens trace, correct vs error-A (שהם vs שה) ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT, ERROR_CONT_A, device)
        print()
        print("--- H3b: logit-lens trace, correct vs error-B (שהם vs הם) ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT, ERROR_CONT_B, device)

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
