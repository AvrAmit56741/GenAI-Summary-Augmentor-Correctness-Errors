"""
Case 9 deep-dive: evidentiality_source_attribution_collapse (דווח כי איים -> הורשע באיומים,
Ministral-3-14B). Follow-up to exp40, which tested only a short, trimmed premise (the Oz paragraph
plus his apology post) and found a clean negative on both proxies (H0 never reproduces it; H1b
context even corrects a context-free bias toward the error).

exp40's own write-up flagged, but never tested, a specific hypothesis: the real error happened
while Ministral-3-14B was summarizing the FULL real article -- a long, multi-story celebrity-
scandal compilation (~5,950 characters, 9 separate stories) -- down to a "thin" 1-2 sentence
summary. exp40's trimmed premise (~1,400 characters, Oz's story only) removed exactly the
compression pressure central to that hypothesis: a model aggressively compressing 9 stories into
1-2 sentences has a much stronger incentive to drop a "merely" evidential nuance than one
compressing a single paragraph. This script tests that directly: same REAL_PREFIX/fork from exp40,
but run under the real, full, untrimmed article -- the actual conditions Ministral-3-14B faced --
and compared side by side with the trimmed version.

Reuses exp40's constants and helper functions directly (imported, not duplicated) for exact
methodological comparability.
"""
import gc
import importlib.util
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("exp40mod", os.path.join(HERE, "exp40_evidentiality_collapse_case9.py"))
exp40mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp40mod)

# The real, full, untrimmed article (paper/results/eval/current_model_summaries_mistral_ministral-
# 3-14b-instruct_targeted.csv, doc_id celebrities-7916308) -- the actual conditions that produced
# the real error, as opposed to exp40's trimmed single-story premise.
PREMISE_FULL = (
    "לא רק \"רוי בוי\": כוכבי הילדים שהתבלבלו\n\n"
    "עפר שכטר, מיכל הקטנה, יובל המבולבל, ג'סיקה בייל ועוד נקלעו לשערוריות בעודם נחשבים לכוכבים אצל "
    "הדור הצעיר • נא להתנהג בהתאם\n\n"
    "הרשת סוערת בעקבות חשיפת הסרטון הישן של כוכב הילדים \"רוי בוי\" - רועי עוז, בו הוא שואל את ילדיו "
    "\"מי רוצה להאכיל בדואי\". התנהגותו השנויה במחלוקת של מי שמוכר את עצמו כמודל לחיקוי לילדים, "
    "הציפה שוב את הדיון בפער שיש לפעמים בין התדמית המסחרית שמוכרת ומוכרת, לבין החיים האמיתיים של "
    "אותם הכוכבים, פער שלפעמים מוביל לנזק של ממש להם ולמעריצים כאחד. אבל \"רוי בוי\" הוא לא כוכב "
    "הילדים היחיד שהסתבך במהלך השנים - קבלו את רשימת הכוכבים השערורייתיים:\n\n"
    "\"רוי בוי\"\n\n"
    "\"רוי בוי\" // צילום: דני מרון\n\n"
    "כוכב הילדים \"רוי בוי\" (רועי עוז) עורר סערה ברשת, כשסרטון שלו נוסע עם ילדיו באוטו ומעודד אותם "
    "להאכיל ילדים בדואים בעוגיות הופץ ברשת. הסרטון אומנם צולם לפני חמש שנים, אך מצא את דרכו "
    "לרשתות החברתיות בסוף השבוע האחרון והצליח לעורר סערה ברשת ומחוצה לה על תוכנה הגזעני והמשפיל, "
    "כולל דרישה לפתיחה בחקירה משטרתית. לאחר הסערה והמתקפה עליו, עוז העלה פוסט התנצלות: \"בשעות "
    "האחרונות מתרוצץ ברשת סרטון מטיול משפחתי פרטי מלפני חמש שנים, אני רוצה להביע את צערי העמוק על "
    "הדברים הנאמרים בו, הם אינם ראויים להיאמר. זו לא דרכי לחנך כך את ילדיי וזו לא הדרך לחנך אף ילד "
    "אחר. דרכי היא דרך של אהבת אדם ובדרך זו אמשיך ללכת\".\n\n"
    "ב-2016 שמו של עוז עלה לכותרות, לאחר שדווח כי איים באקדח על נערים שהרעישו מחוץ לביתו. חקירת "
    "המשטרה העלתה כי לא נשא נשק ובסופו של דבר הוא אף הגיש תביעה נגדית נגד הנערים.\n\n"
    "• נצפה בהפגנה: \"רוי בוי\" על סוס\n\n"
    "• \"רוי בוי\" הוא שצילם את הסרטון הגזעני\n\n"
    "טל מוסרי\n\n"
    "טל מוסרי // צילום: אריק סולטן\n\n"
    "כוכב הילדים האהוב טל מוסרי הצליח לגרום ללא פחות מרעידת אדמה בעולם הילדים המתקתק והתמים, "
    "כשבמאי 2015 הכריז באינסטגרם שלו שהוא מסיים את דרכו בערוץ הילדים לאחר 18 שנים כמנחה. כשהתברר "
    "שהסיבה הייתה מעבר לערוץ ניקלודיאון, מוסרי זכה לכינוי \"בוגד\" והרשת הוצפה בשלל פוסטים, ממים "
    "ותגובות מטרילות על המעבר, כולל קבוצת פייסבוק בשם \"נפגעי טל מוסרי\" שנפתחה.\n\n"
    "• צפו: נחשף הקשר בין טל מוסרי לאורטל עמר\n\n"
    "מיכל הקטנה ומיקי מוכתר\n\n"
    "מיכל הקטנה, מיקי מוכתר // צילום: רפי דלויה\n\n"
    "שתי כוכבות הילדים האהובות, מיכל הקטנה ומיקי מוכתר, הצליחו להרגיז לא מעט מעריצים (והורים) "
    "בינואר השנה, כשהתגלה ששיער שכביכול גזרו ותרמו לטובת קמפיין \"צמה של עוצמה\" בשיתוף עמותת זכרון "
    "מנחם ופנטן כלל לא היה שלהן. השתיים הצטלמו כשהן אוחזות בצמה שכביכול נגזזה ממחלפותיהן, אך "
    "בהמשך נחשף ה\"בלוף התקשורתי\", כשעלו להופיע עם שיערן המקורי. לאחר החשיפה אצלנו ב\"ישראל היום\", "
    "נמסר מטעם השתיים כי הנושא מאוד חשוב וקרוב לליבן והן הגיעו לאירוע ההשקה של הקמפיין במטרה "
    "להעלות את המודעות. את גזירת השיער האמיתית התחייבו לבצע עם סיום המופע שלהן \"מותק גיבורי "
    "החלומות\".\n\n"
    "• הלם: הכוכבות לא באמת תרמו שיער\n\n"
    "יובל המבולבל\n\n"
    "יובל שם טוב // צילום: יוסי זליגר\n\n"
    "כוכב הילדים האהוב יובל שם טוב, מצא את עצמו מככב בכותרות בנסיבות פליליות בשנת 2019, כששמו "
    "נקשר בפרשת סמים מתוקשרת. שם טוב הורשע בשימוש בקוקאין במסגרת הסדר טיעון, ונגזרו עליו מאסר על "
    "תנאי למשך שלושה חודשים, 2,500 שקל קנס ו-300 שעות לתועלת הציבור. בשלב הטיעונים לעונש ביקש שם "
    "טוב להתנצל ואמר: \"אני רק רוצה לנצל את הבמה הזו ולבקש סליחה מההורים שלי, מהאישה שלי, מהילדים "
    "שלי ומהקהל שאני מהווה בשבילו דוגמה. אני לוקח אחריות מלאה על כל מה שעשיתי\".\n\n"
    "• יובל המבולבל: \"אני רק מבקש להמשיך להופיע\"\n\n"
    "• צפו: יובל המבולבל מגיע אליכם הביתה\n\n"
    "עפר שכטר\n\n"
    "עפר שכטר // צילום: צ'ינו פפראצי\n\n"
    "למרות הלוק התמים, עפר שכטר נושא כבר שנים את כתר ה\"הילד הרע\", ומצליח למצוא את עצמו מככב "
    "בכותרות בשלל פרובוקציות. זו שכנראה תיזכר לו לתמיד, היא שערוריית הישבן החשוף מתחילת הקריירה "
    "שלו כמנחה בתוכנית הנוער \"אקזיט\" אי שם בשנת 2004. בתקרית המדוברת, שכטר חשף את ישבנו בפני קהל "
    "של 20,000 בני נוער בהופעה. האקט הפרובוקטיבי עורר זעם כה גדול, עד כי שכטר מצא עצמו נחקר "
    "באזהרה במשטרה ומשוחרר בערבות.\n\n"
    "ג'סיקה בייל\n\n"
    "ג'סיקה בייל // צילום: רויטרס\n\n"
    "בשנת 2020 ג'סיקה בייל כיכבה בסדרה המצליחה \"הרקיע השביעי\", ולשם בערך גם הגיע הזעם של רבים "
    "כשזו הצטלמה בחזה חשוף למגזין \"גיר\" בהיותה בת 17. מפיקי הסדרה זעמו כל כך על הצילומים, עד שנקטו "
    "בהליכים משפטיים נגד המגזין. בייל התנצלה מאוחר יותר ואמרה כי הולכה שולל והתמונות שפורסמו היו "
    "שונות מאלו שהוסכם עליהן כשהייתה על הסט.\n\n"
    "ג'יימי לין ספירס\n\n"
    "ג'יימי לין ספירס // צילום: רויטרס\n\n"
    "אחותה הצעירה של בריטני עמדה במרכזה של סערה תקשורתית וכמובן רכילותית, כשבשנת 2007 בהיותה בת "
    "16 בלבד נכנסה להיריון. ג'יימי לין ספירס כיכבה אז בסדרת הנוער של ניקלודיאון \"זואי 101\". היא לא "
    "שבה להופיע בסדרה, ובמשך שנים השמועות בתעשייה טענו שפוטרה בעקבות ההיריון. לפני כשנה ספירס "
    "ביקשה, לטענתה, לתקן עוול של שנים לתדמיתה, וחשפה כי השמועה על הפיטורים אינה נכונה וכי עזבה "
    "את הסדרה מכיוון שהחוזה שלה נגמר.\n\n"
    "ג'נט מקארדי\n\n"
    "ג'נט מקארדי // צילוםף Getty Images\n\n"
    "ג'נט מקארדי מצאה עצמה מככבת בכותרות בשנת 2014, כשתמונות סלפי חושפניות שלה נפוצו ברשת. ג'נט "
    "כיכבה אז לצד אריאנה גרנדה בסדרת הנוער \"סאם וקאט\" בערוץ ניקלודיאון. הסדרה לא חודשה לעונה "
    "נוספת, ומקארדי אף לא הסתירה את זעמה הרב על הרשת ועל היחס הלא מקצועי כלפיה, כפי שטענה בציוצים "
    "שהעלתה. השחקנית החרימה את טקס פרסי הילדים שנערך באותה השנה וכתבה ברדיט: \"אני לא מודל לחיקוי, "
    "לא טוענת שאני כזאת, לא מנסה להיות מודל לחיקוי וגם לא רוצה. למרות כל החיוכים והלבבות, זה עולם "
    "שמלא בשליליות ושיפוטיות\".\n\n"
    "כשנשאלה לאחר ירידת הסדרה אם תמשיך לעבוד עם ניקלודיאון, השיבה כי עזבה את הסדרה כדי להמשיך "
    "בחייה. בכל הנוגע לטענות שהשמיעה נגד היחס של הרשת אליה סירבה להרחיב, אך רמזה כי היחס היה עוין "
    "ולא הוגן במיוחד לעומת זה שזכתה לו הקולגה לסדרה אריאנה גרנדה, שגם עמה היחסים היו טעונים.\n\n"
    "טיילור מומסן\n\n"
    "טיילור מומסן // צילום: Getty Images\n\n"
    "טיילור מומסן כיכבה בסדרה המצליחה \"אחת שיודעת\", אך דבר אחד שלא ידעה כנראה הוא איך להתנהג "
    "מחוץ לסט הצילומים. ב-2010 נודע כי השחקנית פוטרה מהסדרה: לפי הדיווחים, הפיטורים הגיעו בשל "
    "התנהגותה הפרועה, שכללה לבוש והתנהלות פרובוקטיביים במיוחד והתנהגות בלתי נסבלת על הסט. מומסן "
    "ייסדה את להקת הרוק פאנק The Pretty Reckless, מה שהוביל לטרנספורמציה שלה מילדה מתוקה לרוקרית "
    "עצבנית, וכלל טקסטים עצבניים, איפור כבד ולבוש פרובוקטיבי.\n\n"
    "טים גאן, מנטור הריאליטי \"פרויקט מסלול\", שלקח חלק בפרק אחד ב\"אחת שיודעת\", סיפר שהעבודה איתה "
    "על הסט הייתה סיוט וכי מדובר בדיווה עם התנהגות פאתטית ובלתי אפשרית לעבודה. מומסן עצמה גם "
    "יצאה נגד קולגות דוגמת מיילי סיירוס, כשאמרה בראיון שאין לה רצון להיות כמו סיירוס רודפת התהילה "
    "וכי היא עושה מוזיקה אמיתית."
)

MODELS = {
    "Qwen3-8B": ("Qwen/Qwen3-8B", torch.bfloat16),
}


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}\n", flush=True)
    print(f"PREMISE_FULL length: {len(PREMISE_FULL)} chars "
          f"(vs. exp40's trimmed premise: {len(exp40mod.PREMISE)} chars)\n", flush=True)

    for model_name, (model_id, dtype) in MODELS.items():
        print(f"{'='*78}\nMODEL: {model_name}\n{'='*78}", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        model.to(device)
        model.eval()
        print("model loaded\n", flush=True)
        enable_thinking = False if "Qwen3" in model_id else None

        try:
            print("--- H0, FULL premise (9 stories, real compression pressure) ---")
            gen_full = exp40mod.reproduce(model, tokenizer, PREMISE_FULL, enable_thinking, device, max_new_tokens=120)
            print(f"generated: {gen_full!r}")
            has_hedge_full = any(m in gen_full for m in ["דווח", "נטען", "לכאורה", "כביכול", "נחשד"])
            has_collapse_full = "הורשע" in gen_full
            mentions_oz_full = "עוז" in gen_full
            print(f"keeps a hedge: {has_hedge_full}  |  asserts conviction flatly: {has_collapse_full}  |  "
                  f"mentions Oz at all: {mentions_oz_full}\n")
        except Exception as e:
            print(f"H0 FULL generation failed: {e!r} -- skipping, continuing to forced-scoring tests\n", flush=True)

        try:
            print("--- H0, TRIMMED premise (exp40's original, single story) ---")
            gen_trim = exp40mod.reproduce(model, tokenizer, exp40mod.PREMISE, enable_thinking, device, max_new_tokens=120)
            print(f"generated: {gen_trim!r}")
            has_hedge_trim = any(m in gen_trim for m in ["דווח", "נטען", "לכאורה", "כביכול", "נחשד"])
            has_collapse_trim = "הורשע" in gen_trim
            mentions_oz_trim = "עוז" in gen_trim
            print(f"keeps a hedge: {has_hedge_trim}  |  asserts conviction flatly: {has_collapse_trim}  |  "
                  f"mentions Oz at all: {mentions_oz_trim}\n")
        except Exception as e:
            print(f"H0 TRIMMED generation failed: {e!r} -- skipping, continuing to forced-scoring tests\n", flush=True)

        print("--- H1b fork, under FULL-article compression pressure vs. TRIMMED ---")
        prompt_full = exp40mod.build_prompt(tokenizer, PREMISE_FULL, enable_thinking)
        prefix_full = prompt_full + " " + exp40mod.REAL_PREFIX
        lp_c_full = exp40mod.continuation_logprob(model, tokenizer, prefix_full, exp40mod.CORRECT_CONT_TOK, device)
        lp_e_full = exp40mod.continuation_logprob(model, tokenizer, prefix_full, exp40mod.ERROR_CONT_TOK, device)
        print(f"  FULL article:    correct=' נחשד' logprob={lp_c_full:.3f}  error=' הורשע' logprob={lp_e_full:.3f}  "
              f"diff={lp_c_full - lp_e_full:+.3f}")

        prompt_trim = exp40mod.build_prompt(tokenizer, exp40mod.PREMISE, enable_thinking)
        prefix_trim = prompt_trim + " " + exp40mod.REAL_PREFIX
        lp_c_trim = exp40mod.continuation_logprob(model, tokenizer, prefix_trim, exp40mod.CORRECT_CONT_TOK, device)
        lp_e_trim = exp40mod.continuation_logprob(model, tokenizer, prefix_trim, exp40mod.ERROR_CONT_TOK, device)
        print(f"  TRIMMED premise: correct=' נחשד' logprob={lp_c_trim:.3f}  error=' הורשע' logprob={lp_e_trim:.3f}  "
              f"diff={lp_c_trim - lp_e_trim:+.3f}")

        shift = (lp_c_full - lp_e_full) - (lp_c_trim - lp_e_trim)
        print(f"  SHIFT caused by the full 9-story compression pressure: {shift:+.3f} "
              f"({'moves toward error -- supports the compression hypothesis' if shift < 0 else 'moves toward correct, or no real effect -- does not support it'})\n")

        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        print()


if __name__ == "__main__":
    main()
