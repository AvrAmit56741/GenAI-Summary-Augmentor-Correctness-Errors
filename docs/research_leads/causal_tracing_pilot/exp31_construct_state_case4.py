"""
Case 4: construct-state (סמיכות) confusion -- a genuinely Hebrew-morphology-specific category
(`construct_state_confusion` in representation_geometry_pilot/dataset.py, n=2, never causally
traced) found in the SAME article as case 3 (GPT-3.5-Turbo, doc_id business-11034367), so no new
screening was needed.

THE REAL ERROR: the premise's agent is a construct-state-headed COMPOUND subject: "ועדי העובדים
וההסתדרות" (lit. "committees-of-the-workers and-the-Histadrut" -- "ועדי העובדים" is itself a
construct-state noun phrase, committees bound to workers) performing the action "יסגרו וינעלו"
(they-will-close and they-will-lock, 3rd-person plural future). The generated summary simplifies
this down to the generic "העובדים" ("the workers") doing the same action in present-participle
form ("מתכננים לסגור ולנעול", "are planning to close and lock") -- losing BOTH the construct-state
structure AND the specific leadership-vs-rank-and-file distinction. This is specifically about
Hebrew's construct-state (סמיכות) mechanism: a bound noun phrase whose head cannot stand alone
without its complement, unlike English's "the workers' committees," which decomposes cleanly into
independent words. No analog in English's morphology for *this specific* failure mode (losing the
bound relationship, not just a word).

Same method as case 3: GPT-3.5-Turbo is closed-weight, so reproduction is attempted on the two
open-weight models this project can inspect (DictaLM-3.0-1.7B, Qwen3-8B), using GPT-3.5's own real
generated prefix text (not necessarily reproduced by the open models) as the context, exactly as
case 1 used the real erroneous prefix regardless of which model's own forward pass is being probed.

Hypotheses:
  H0: does either open-weight model, generating fresh from the article, also simplify this
      construct-state subject?
  H1: teacher-forced minimal pair -- given the real prefix up to this point, does raw log-probability
      already favor the wrong (simplified) subject over the correct (construct-state) one?
  H2: zero-context control -- does the generic "העובדים" win over the specific construct-state
      phrase even with NO article content at all (a generic-simplicity bias, the same falsification
      shape as case 2's frequency-weakness hypothesis)?
  H3: logit-lens trace across layers at the point of divergence.
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"
HERE = os.path.dirname(os.path.abspath(__file__))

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
    "DictaLM-3.0-1.7B": ("dicta-il/DictaLM-3.0-1.7B-Instruct", torch.float32),
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}

# GPT-3.5-Turbo's own real generated prefix, up to the point right before the construct-state
# subject in question (used as context regardless of which model is being probed, same method
# as case 1's PREFIX_A).
REAL_PREFIX = (
    "מאות עובדי טבע מתבצרים במפעלי החברה בירושלים וברחבי הארץ במחאה על פיטורי הענק בחברה. "
    "ראש הממשלה בנימין נתניהו ושר האוצר משה כחלון יפגשו עם מנכ\"ל ענקית התרופות, קאר שולץ, כדי "
    "לדון במשבר. נתניהו וכחלון יציגו דרישה ברורה לפטר יותר עובדים בחו\"ל ולצמצם את רוע הגזירה "
    "בישראל. ראש הממשלה החליט על הקמת צוות שרים לטיפול במשבר בטבע וקבע דיון מחר על גיוס תוכנית "
    "ממשלתית אחידה."
)
CORRECT_CONT = " ועדי העובדים וההסתדרות יסגרו וינעלו את שערי הברזל במפעל בכפר סבא."
ERROR_CONT = " העובדים מתכננים לסגור ולנעול את שערי הברזל במפעל בכפר סבא."

ZERO_CONTEXT_PREFIX = "ידוע כי"
ZERO_CORRECT = " ועדי העובדים וההסתדרות יסגרו את השער."
ZERO_ERROR = " העובדים יסגרו את השער."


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
        has_construct = "ועדי העובדים וההסתדרות" in gen or "ועדי העובדים" in gen
        print(f"contains construct-state subject (ועדי העובדים...): {has_construct}\n")

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        print("--- H1: teacher-forced minimal pair (construct-state vs. simplified subject) ---")
        lp_correct = continuation_logprob(model, tokenizer, prefix_with_real, CORRECT_CONT, device)
        lp_error = continuation_logprob(model, tokenizer, prefix_with_real, ERROR_CONT, device)
        print(f"  'ועדי העובדים וההסתדרות...' (correct)  logprob={lp_correct:.3f}")
        print(f"  'העובדים מתכננים...'        (error)    logprob={lp_error:.3f}")
        print(f"  diff (correct-error) = {lp_correct - lp_error:+.3f}  -> "
              f"{'CORRECT preferred' if lp_correct > lp_error else 'ERROR preferred (reproduces the confusion)'}\n")

        print("--- H2: zero-context control (no article content at all) ---")
        lp_correct_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ZERO_CORRECT, device)
        lp_error_zero = continuation_logprob(model, tokenizer, ZERO_CONTEXT_PREFIX, ZERO_ERROR, device)
        print(f"  (no article) construct-state logprob={lp_correct_zero:.3f}  simplified logprob={lp_error_zero:.3f}")
        print(f"  diff = {lp_correct_zero - lp_error_zero:+.3f}  -> "
              f"{'construct-state wins context-free' if lp_correct_zero > lp_error_zero else 'simplified wins even with NO article content'}\n")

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
