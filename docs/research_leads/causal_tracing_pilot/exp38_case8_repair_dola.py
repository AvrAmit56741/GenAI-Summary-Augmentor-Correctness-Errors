"""
Repair experiment, case 8 (morphological connective confusion, שהואשמו -> והואשמו,
exp35). First repair attempt targeted at any of cases 3-8 -- all prior repair work
(exp27/exp28 DoLa, activation steering, prompt-specificity) only ever touched cases
1 and 2. Case 8 is the obvious first target: it is the ONE case in the whole project
confirmed directly on the model that actually produced the real error (DictaLM-3.0),
not a proxy, and its diagnosed cause (exp35) has exactly the shape DoLa is built for --
a genuine, confirmed, context-free bias toward the wrong (conjunction) reading (H2),
overridden only by a razor-thin margin at the real single-token decision point
(H1b: DictaLM +0.29 log-prob points, the thinnest margin anywhere in this project),
with a causal signal that resolves very late across layers (Qwen3-8B's logit-lens
trace: wrong ahead for layers 0-33 of 36, correct only overtaking in the last 3).
This is the same "distributed, late-resolving, thin-margin" signature that DoLa
already flipped for cases 1 and 2 (exp27) -- so DoLa is the best-matched first
repair method to try here, not a method chosen at random.

DoLa mechanism (identical implementation to exp27 -- reused verbatim, not
reimplemented, so results are directly comparable to that project's own precedent):
  1. At each continuation token, project every layer's hidden state through the
     model's own final norm + lm_head ("logit lens").
  2. Pick the candidate premature (early/mid) layer with max Jensen-Shannon
     divergence from the final layer's distribution, per token position.
  3. Contrastive log-score = log P_final(token) - log P_premature*(token),
     restricted to the "plausible" vocabulary (adaptive plausibility constraint,
     alpha=0.1 paper default; alpha=0.0 = APC disabled, pure log-ratio contrast).
  4. Sum over continuation tokens -- directly comparable to the plain (final-layer-
     only) teacher-forced logprob diffs already reported in exp35.

Tested on exp35's own three continuation pairs, no content editing:
  - H1b (the real single-token decision point: " שהוא" vs " והוא", shared suffix
    "שמו" held fixed) -- the PRIMARY endpoint, since this is what real greedy
    decoding actually faces and where the margin is thinnest.
  - H1 (the real full attested continuations) -- secondary, confounded by the rest
    of the continuation differing, kept for comparability with exp35's own table.
Run on both DictaLM-3.0 (the actual erring model) and Qwen3-8B (comparison point,
exp35's "latest and weakest resolution" case).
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

REAL_PREFIX = "בעקבות פסק דין ג'בארין זוכו ארבעה יהודים מהימין"
CORRECT_CONT_FULL = " שהואשמו בהסתה ועניינם היה תלוי ועומד לפני בית המשפט העליון"
ERROR_CONT_FULL = " והואשמו בהסתה, ועניינם היה תלוי ועומד לפני בית המשפט העליון"

CORRECT_CONT_TOK = " שהוא"   # the real single-token decision point (primary endpoint)
ERROR_CONT_TOK = " והוא"


def build_prompt(tokenizer, premise, enable_thinking):
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    kwargs = {"enable_thinking": enable_thinking} if enable_thinking is not None else {}
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)


@torch.no_grad()
def plain_continuation_logprob(model, tokenizer, prefix_text, continuation, device):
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
def dola_continuation_logprob(model, tokenizer, prefix_text, continuation, device,
                               candidate_layers, alpha=0.1):
    prefix_ids = tokenizer(prefix_text, return_tensors="pt").input_ids.to(device)
    cont_ids = tokenizer(continuation, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)
    out = model(full_ids, output_hidden_states=True)
    hidden_states = out.hidden_states

    final_norm = model.model.norm
    lm_head = model.lm_head if hasattr(model, "lm_head") else model.get_output_embeddings()

    def layer_logprobs(layer_idx, pos):
        h = hidden_states[layer_idx][0, pos, :]
        logits = lm_head(final_norm(h.unsqueeze(0))).squeeze(0).float()
        return torch.log_softmax(logits, dim=-1)

    start = prefix_ids.shape[1]
    final_layer_idx = len(hidden_states) - 1
    total = 0.0
    chosen_layers = []
    for i in range(cont_ids.shape[1]):
        pos = start - 1 + i
        tok_id = cont_ids[0, i].item()

        final_logprobs = layer_logprobs(final_layer_idx, pos)
        final_probs = final_logprobs.exp()

        best_jsd, best_m_logprobs, best_m = -1.0, None, None
        for m in candidate_layers:
            m_logprobs = layer_logprobs(m, pos)
            m_probs = m_logprobs.exp()
            mix = 0.5 * (final_probs + m_probs)
            mix_log = torch.log(mix.clamp_min(1e-12))
            kl_final = (final_probs * (final_logprobs - mix_log)).sum()
            kl_m = (m_probs * (m_logprobs - mix_log)).sum()
            jsd = (0.5 * (kl_final + kl_m)).item()
            if jsd > best_jsd:
                best_jsd, best_m_logprobs, best_m = jsd, m_logprobs, m
        chosen_layers.append(best_m)

        threshold = alpha * final_probs.max()
        mask = final_probs >= threshold
        contrastive = final_logprobs - best_m_logprobs
        contrastive = contrastive.masked_fill(~mask, float("-inf"))
        contrastive_logprobs = torch.log_softmax(contrastive, dim=-1)
        total += contrastive_logprobs[tok_id].item()

    return total, chosen_layers


def run_pair(model, tokenizer, device, prefix_text, correct_cont, wrong_cont, candidate_layers, label):
    lp_correct_plain = plain_continuation_logprob(model, tokenizer, prefix_text, correct_cont, device)
    lp_wrong_plain = plain_continuation_logprob(model, tokenizer, prefix_text, wrong_cont, device)
    diff_plain = lp_correct_plain - lp_wrong_plain
    print(f"\n  [{label}] PLAIN (final layer only, no DoLa):")
    print(f"    correct logprob={lp_correct_plain:.3f}  wrong logprob={lp_wrong_plain:.3f}  "
          f"diff(correct-wrong)={diff_plain:+.3f}  -> {'CORRECT' if diff_plain > 0 else 'WRONG'}")

    for alpha in (0.1, 0.0):
        lp_correct_dola, layers_c = dola_continuation_logprob(
            model, tokenizer, prefix_text, correct_cont, device, candidate_layers, alpha=alpha)
        lp_wrong_dola, layers_w = dola_continuation_logprob(
            model, tokenizer, prefix_text, wrong_cont, device, candidate_layers, alpha=alpha)
        diff_dola = lp_correct_dola - lp_wrong_dola
        tag = "APC disabled (alpha=0)" if alpha == 0.0 else "alpha=0.1, paper default"
        shift = diff_dola - diff_plain
        print(f"\n  [{label}] DoLa ({tag}):")
        print(f"    correct logprob={lp_correct_dola:.3f}  wrong logprob={lp_wrong_dola:.3f}  "
              f"diff(correct-wrong)={diff_dola:+.3f}  -> {'CORRECT' if diff_dola > 0 else 'WRONG'}")
        print(f"    SHIFT from DoLa vs plain: {shift:+.3f}")
        print(f"    chosen premature layers (correct cont): {layers_c}")
        print(f"    chosen premature layers (wrong cont):   {layers_w}")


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

        prompt = build_prompt(tokenizer, PREMISE, enable_thinking)
        prefix_with_real = prompt + " " + REAL_PREFIX

        probe_ids = tokenizer(prefix_with_real, return_tensors="pt").input_ids.to(device)[:, :4]
        n_total = len(model(probe_ids, output_hidden_states=True).hidden_states)
        candidate_layers = list(range(2, int(n_total * 0.66), 2))
        print(f"  (model has {n_total} hidden-state layers incl. embeddings; "
              f"DoLa candidate premature layers: {candidate_layers})")

        print("\n--- H1b (PRIMARY): real single-token decision point ---")
        run_pair(model, tokenizer, device, prefix_with_real,
                  CORRECT_CONT_TOK, ERROR_CONT_TOK, candidate_layers, "H1b single-token")

        print("\n--- H1 (secondary): real full attested continuations ---")
        run_pair(model, tokenizer, device, prefix_with_real,
                  CORRECT_CONT_FULL, ERROR_CONT_FULL, candidate_layers, "H1 full-phrase")

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
