"""
Case 8: morphological_connective_confusion -- closes the seventh and last gap from the
Hebrew-morphology-category inventory in ../README.md (`morphological_connective_confusion`, n=1
real example, never causally traced). After this, all 7 known Hebrew-morphology error families in
`representation_geometry_pilot/dataset.py` have been causally traced at least once.

THE REAL ERROR: this is the one case in the whole project found directly from our OWN pipeline's
real output, not a proxy test on a closed-weight model. Source: `paper/figures_src/
fig6_model_error_catalog.tex` (fully independently verified), cross-checked here against the raw
generation itself in `paper/results/eval/current_model_summaries_dictalm3.csv` (row 9, doc_id
218050, Wikipedia article on "הסתה"/incitement). DictaLM-3.0-1.7B-Instruct -- one of this project's
own two standard open-weight models -- really produced this error when summarizing the article.

The source says: "...זוכו ארבעה יהודים מהימין **שהואשמו** בהסתה ועניינם היה תלוי ועומד..." -- four
right-wing Jews **who had been** accused of incitement were acquitted (שהואשמו = ש- relativizer,
introducing a restrictive relative clause explaining who these four people are -- the accusation is
backstory, not a new event). DictaLM-3.0's generated summary instead says: "...זוכו ארבעה יהודים
מהימין **והואשמו** בהסתה..." -- were acquitted **and** [were] accused of incitement (והואשמו = ו-
conjunction, "and"). The verb itself (הואשמו, "were accused") is identical; only the one-letter
bound prefix changes, from the subordinating relativizer ש- to the coordinating conjunction ו-.
That single letter converts "four Jews [who had already been accused] were acquitted" (accusation
as background, acquittal as the actual event) into "four Jews were acquitted AND were accused"
(two sequential, unrelated-looking events, reversing which came first and garbling the causal
story of what the ruling actually did). English marks this distinction with two different whole
words ("who" vs. "and"); Hebrew marks it with a single bound consonant on the same verb --
genuinely morphology-internal and with no clean concatenative-language analog, same shape as case
6's שהם/שה/הם clitic-prefix ambiguity but here on a verb rather than a proper name.

Because the real error is already on an inspectable model, this case skips the "test on a proxy"
caveat that applies to cases 2-7 (whose originating models -- GPT-3.5, GLM, Qwen3-14B, gpt-oss-20B
-- are closed-weight or too large to inspect locally):

  H0: does DictaLM-3.0, using THIS project's own prompt template (which may differ slightly from
      whatever produced the original catalogued row), still reproduce the error?
  H1: teacher-forced minimal pair, in the article's own context, comparing the two real attested
      continuations (correct relativizer vs. the real erroneous conjunction).
  H1b: a cleaner single-token probe at the exact point of divergence -- " שהוא" vs. " והוא" (the
      shared suffix "שמו" is held fixed either way).
  H2: zero-context control -- a generic "four people were acquitted ___" sentence with no article
      content, to check whether the conjunction has any baseline frequency advantage over the
      relativizer.
  H3: logit-lens trace at the point of divergence, on both DictaLM-3.0 and Qwen3-8B (the second
      project-standard model, as a comparison point even though it didn't produce this error).
"""
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"

PREMISE = (
    "הסתה היא ניסיון לשכנע אדם או קבוצת בני אדם לבצע מעשה שלילי, בדרך כלל פשע. במקרים רבים "
    "מבדילים בין עבירה פלילית מסוג שידול המתייחסת לשכנוע אדם בודד, לבין הסתה המתייחסת לשכנוע "
    "ציבור של אנשים. במדינות רבות (במיוחד באירופה), קיימים חוקים כוללניים המגדירים כעבירה כל "
    "ניסיון הסתה לביצוע מעשה הנוגד את החוק. בישראל, בנוסף לעבירה כללית של שידול, חוק העונשין "
    "מציין במפורש מעשים אחדים אשר הסתה לעשותם מהווה עבירה פלילית. להתגבשות עבירת הסתה יש צורך "
    "בהוכחת הסתברות אובייקטיבית שהדיבורים יהפכו למעשים. כמו כן, נדרש להוכיח שהמתבטא התכוון "
    "במפורש לתוצאות הפליליות אליהן הסית. בארצות הברית, עבירת הסתה (solicitation) חלה בין אם "
    "העבירה בוצעה ובין אם לאו. לעומת זאת, באירופה, כאשר העבירה לא התרחשה, השידול מכונה "
    "\"incitement\", וכאשר העבירה בוצעה, המסית מועמד לדין על קשירת קשר.  סוג מיוחד של הסתה הם "
    "דברי שִׂטְנָה: העברה של מסרים לקהל שומעים, שיש בהם כדי לגרוע מערכו או מכבודו של אדם או של "
    "קבוצה אנושית, על בסיס מאפיינים כמו גזע, דת, לאום או נטייה מינית. דברי שטנה יכולים להיות "
    "נאום, מחווה, קריקטורה, סרט קולנוע, מסר כתוב או מיצג, שיש בהם כדי לקדם או לעודד אלימות, בין "
    "בני אדם או קבוצות, או להטיל מורא בפרט או בקבוצה, או להוריד מערכם או כבודם. במדינות מסוימות "
    "דברי שטנה עלולים להיות מנוגדים לחוק ולהיחשב להסתה. ייתכנו בחוק סיווגים שונים של אדם או "
    "קבוצה, תחת מאפיינים דוגמת גזע, מגדר, שיוך אתני, לאום, דת או נטייה מינית. דברי השטנה, יחד עם "
    "דמוניזציה (סוג של דברי שטנה בה מושא השנאה מוצג כדמוני או לא-אנושי), נחשבים להסתה בארצות "
    "רבות גם אם אין בהן קריאה מפורשת להפעלת אלימות, שכן הם מתירים את דמו של מושא השנאה ומעודדים "
    "אלימות נגדם בהציגם אותו כשורש הרוע ומבטלים את זכותו לחיים, בריאות וביטחון. לעיתים קרובות "
    "הסתה לביצוע אלימות משלבת ברטוריקה שלה דברי שטנה ודמוניזציה, כאשר הדוגמה הידועה ביותר היא "
    "ההסתה נגד היהודים בגרמניה הנאצית, שהובילה לאלימות (הן מאורגנת והן ספונטנית) נגדם ולבסוף "
    "לשואה.  סעיף 33 לחוק העונשין קובע שהעונש על שידול לעשות עבירה הוא מחצית העונש על העבירה "
    "עצמה. בנוסף, החוק מציין במפורש סוגים אחדים של הסתה המהווים עבירה פלילית:  הסתה להשתמטות "
    "משירות צבאי (סעיף 109). הסתה של חייל לאי ציות לפקודה חוקית (סעיף 110). הסתה לגזענות (סעיף "
    "144ב): פרסום דבר במטרה להסית לרדיפה, השפלה, ביזוי, גילוי איבה עוינות או אלימות או גרימת "
    "מדנים כלפי ציבור או חלקים של האוכלוסייה והכל בשל צבע או השתייכות לגזע או למוצא לאומי - "
    "אתני. קיים סייג שאומר כי פרסום ציטוט מתוך כתבי דת וספרי תפילה או שמירה על פולחן של דת לא "
    "יתפס כהסתה אם הציטוט לא נעשה מתוך מטרה להסית לגזענות. הסתה לאלימות או טרור (סעיף 144ד2): "
    "משמעותה פרסום קריאה, דברי שבח, אהדה או עידוד לעבירה הפוגעת בגופו של אדם או המעמידה אדם "
    "בסכנת מוות או בסכנת חבלה חמורה, ועל פי תוכנו של הפרסום המסית והנסיבות שבהן פורסם, יש אפשרות "
    "ממשית שיביא לביצוע המעשה. הסתה למעשי איבה כלפי מדינה ידידותית (סעיף 166). הסתה להימנע "
    "מתשלומי חובה (סעיף 289). בחוק יסוד: הכנסת נקבע כי \"רשימת מועמדים לא תשתתף בבחירות לכנסת "
    "ולא יהיה אדם מועמד בבחירות לכנסת, אם יש במטרותיה או במעשיה של הרשימה או במעשיו של האדם, לפי "
    "העניין, במפורש או במשתמע ... הסתה לגזענות\". בשנת 2005 הוצע לתקן את חוק העונשין כך שיהיה "
    "ניתן להרשיע אדם בהסתה לאלימות גם אם אין ודאות קרובה שהשומעים את דברי ההסתה יפעלו על פיהם.  "
    "פסק דין אלבה נגד מדינת ישראל שניתן בשנת 1996 נחשב לפסק דין שהרחיב את תחולת עבירת ההסתה. "
    "מספר שנים לאחר מכן, בפסק דין ג'בארין קבע בית המשפט העליון שתחולתו שעבירת ההמרדה הנוגעת "
    "לדברי שבח ועידוד למעשי אלימות מוגבלת לפרסום דברי שבח ועידוד למעשי אלימות של ארגון טרור ובכך "
    "שינה את שנקבע בפסק דין אלבה. בעקבות פסק דין ג'בארין זוכו ארבעה יהודים מהימין שהואשמו בהסתה "
    "ועניינם היה תלוי ועומד לפני בית המשפט העליון וכן בוטלה הרשעתו החלוטה של איש ימין שהביע שמחה "
    "על רצח רבין. הצעה לתקן את החוק באופן שירחיב את תחולת עבירת ההסתה נפלה על חודו של קול.  בגלל "
    "הרגישות באכיפת עבירת ההסתה אל מול חופש הביטוי, נדרשת המשטרה לאישור הפרקליטות לפתיחת חקירה "
    "בעבירת הסתה. במכתב הנחיות למשטרה מספטמבר 2004 קבע היועץ המשפטי לממשלה שהמשטרה תוכל לפתוח "
    "בחקירה מלאה לגבי הסתה, ללא אישור הפרקליטות, כאשר אדם קורא מול קהל בצורה מפורשת לאלימות "
    "כנגד נבחר ציבור. כאשר הקריאה היא באמצעי התקשורת ולא אל מול קהל, קובע המכתב שניתן לנהל חקירה "
    "אך אין לחקור את החשוד ללא אישור הפרקליטות. לעומת זאת, כאשר הקריאה לאלימות היא מרומזת, קובע "
    "המכתב שאין לפתוח בחקירה ללא אישור הפרקליטות. היועץ מזוז הביע את דעתו, שיש להשתמש בחוק נגד "
    "הסתה רק במקרים קיצוניים. במכתב מיוני 2005 לחבר הכנסת אריה אלדד, קבע היועץ המשפטי לממשלה, "
    "מני מזוז, שכרזות דוגמת \"שרון דיקטטור\", \"הטרנספר לא יעבור\" ו\"ההתנתקות קורעת את העם\" "
    "אינן מהוות הסתה. בספטמבר 2012 גזר בית משפט בנצרת עונש של שלוש שנות מאסר על האימאם "
    "המוסלמי-סוני נאזם אבו סלים לאחר שהורשע בהסתה לאלימות ולטרור ובתמיכה בארגון טרור. בית המשפט "
    "קבע כי דברי התמיכה שלו באל-קאעידה, בג'יהאד העולמי ובשימוש באלימות - \"גרמו באופן ישיר "
    "לאימוץ קריאות התמיכה בארגון הטרור וההסתה לאלימות על ידי מי מאלו שנחשפו אליהם, באופן שהובילם "
    "לביצוע מעשי אלימות קשים עד כדי רצח יהודי, חטיפה ושוד של יהודי נוסף וכן תקיפות של נוצרים\". "
    "ב-2015 נגזרו כנגד מזכ\"ל תנועת פת\"ח בירושלים, עומר שלבי, תשעה חודשי מאסר בפועל ועוד חמישה "
    "על תנאי, על הסתה בפייסבוק ."
)

MODELS = {
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# The real article's own phrasing, up to the exact point of divergence.
REAL_PREFIX = "בעקבות פסק דין ג'בארין זוכו ארבעה יהודים מהימין"
CORRECT_CONT_FULL = " שהואשמו בהסתה ועניינם היה תלוי ועומד לפני בית המשפט העליון"   # real source
ERROR_CONT_FULL = " והואשמו בהסתה, ועניינם היה תלוי ועומד לפני בית המשפט העליון"     # real DictaLM-3.0 error

CORRECT_CONT_TOK = " שהוא"   # the real single-token divergence point (shared suffix "שמו" held fixed)
ERROR_CONT_TOK = " והוא"

ZERO_CONTEXT_PREFIX = "ארבעה אנשים זוכו"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


def probe_tokenization(tokenizer):
    print("--- vocabulary probe: ש- relativizer vs. ו- conjunction prefix on the same verb ---")
    for w in [" שהואשמו", " והואשמו", "שהואשמו", "והואשמו"]:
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
        has_correct = "שהואשמו" in gen
        has_error = "והואשמו" in gen
        mentions_gvarin = "ג'בארין" in gen or "זוכו" in gen
        print(f"contains correct relativizer 'שהואשמו': {has_correct}  |  "
              f"contains error conjunction 'והואשמו': {has_error}  |  "
              f"mentions the Jabarin ruling/acquittal at all: {mentions_gvarin}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced comparison of the two REAL attested continuations ---")
        lp_correct_full = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_FULL, device)
        lp_error_full = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_FULL, device)
        print(f"  ' שהואשמו...' (correct, relativizer, real source)   logprob={lp_correct_full:.3f}")
        print(f"  ' והואשמו...' (error, conjunction, real DictaLM output) logprob={lp_error_full:.3f}")
        print(f"  diff (correct-error) = {lp_correct_full - lp_error_full:+.3f}\n")

        print("--- H1b: single-token minimal pair at the exact point of divergence ---")
        lp_correct_tok = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, device)
        lp_error_tok = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT_TOK, device)
        print(f"  ' שהוא' (correct, relativizer)  logprob={lp_correct_tok:.3f}")
        print(f"  ' והוא' (error, conjunction)    logprob={lp_error_tok:.3f}")
        print(f"  diff (correct-error) = {lp_correct_tok - lp_error_tok:+.3f}  -> "
              f"{'CORRECT preferred' if lp_correct_tok > lp_error_tok else 'ERROR preferred (reproduces the confusion)'}\n")

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, CORRECT_CONT_TOK, device)
        lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ERROR_CONT_TOK, device)
        print(f"  (no article) correct=' שהוא' logprob={lp_correct_zero:.3f}  "
              f"error=' והוא' logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'correct (relativizer) wins context-free' if lp_correct_zero > lp_error_zero else 'error (conjunction) wins even with NO article content'}\n")

        print("--- H3: logit-lens trace at the point of divergence ---")
        logit_lens_trace(model, tokenizer, prefix_with_real, CORRECT_CONT_TOK, ERROR_CONT_TOK, device)

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
