"""
exp47_pronoun_reference_case12.py

Case 12 -- pronoun_reference_errors, first new category attempted under the new
Hebrew Factual Error diagnostic protocol (../hebrew_factual_error_diagnostic_protocol.md).
Runs Step 0 (reproducibility gate) FIRST, before any causal diagnosis -- the lesson from
cases 3/5/7/11's live retests this session.

Real error (finding_id 175, model DictaLM 2.0, doc_id culture-3665096, Israel_Hayom
"Married at First Sight" recap): the premise says "...לפחות הוא [דני] יוכל להתבאס על אוכל
בירח הדבש שלהם, שיתרחש בסיישל. זוג שלא זכה לצאת את גבולות הארץ ... הוא קארין ואיתמר" --
i.e. Shani & Danny's honeymoon is in Seychelles; Karin & Itamar are the couple who did NOT
leave the country. The real generated summary REVERSED this: "הזוגות יוצאים לירח דבש, קארין
ואיתמר בסיישל, בעוד שני ודני נשארים בארץ" -- a possessive/anaphoric-pronoun misattribution
(the "חבור" pronoun errors in this project's own taxonomy), swapping which couple traveled.

DictaLM 2.0 (dicta-il/dictalm2.0-instruct) is open-weight and was the REAL erring model --
no proxy needed. This script reproduces the EXACT original generation conditions (prompt
template + decoding params from summary_augmentation/summaries_generator.py's summary_dicta(),
do_sample=True, temperature=0.1, top_p=0.9 -- note: the original generation was already
SAMPLING, not greedy, so some non-reproduction is expected and must be reported as a real
recurrence RATE, not a yes/no) for N=10 trials and classifies each output.
"""
import os
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/dictalm2.0-instruct"

PREMISE = (
    "\"חתונה ממבט ראשון\": לא רק אשכנזים תל אביבים, עכשיו גם פרסים תל אביבים בחתונמי עושים "
    "אפליה מתקנת כדי לצאת ידי חובה • קארין ואיתמר מתנסים באקסטרים קרמיקה וצולחים ריב ראשון "
    "שומעים? הבאנו כלה פרסית! כן, פרסית-פרסית. אסלית, כמו שאומרים. רגע, בעצם אומרים פרסית או "
    "פרסייה? מה זה משנה, העיקר שיש כלה ושהיא פרסית. מפרס. או איראן. מכירים ריטה? מכירים לירז "
    "צ'רכי? אז כזאת. כמו שטיח, כמו חתול. ידעתם שחתולים פרסים נוטים למחלות יותר מחתולים "
    "מעורבים, כי מדובר בסופו של דבר בגזע שמתרבה עם עצמו? אז בדיוק בשביל זה הבאנו לה חתן פרסי "
    "בעצמו. טוב, חצי. אבל הוא מחובר לצד הפרסי שלו יותר מלצד הפולני, ואם תפגשו את אבא שלו לא "
    "תהיה לכם בעיה להבין למה. כבר הזכרנו שמדובר בכלה ובחתן פרסיים? אמרנו את זה? פרסי, פרסי, "
    "פרסי. זהו, המילה הזו איבדה כל משמעות. כן, בהפקת \"חתונה ממבט ראשון\" רוצים שתדעו, למקרה "
    "שלא שמתם לב, שהם לא מלהקים לתוכנית רק אשכנזים תל אביבים עם בעיות אמון ויצירת קרבה. הם "
    "לגמרי מביאים לכאן גם פרסים תל אביבים עם בעיות אמון ויצירת קרבה. ולראיה: שני - קרייריסטית, "
    "גבוהה, פרסית למקרה שלא אמרנו, ומי שנראה שאיבדה כל אמון במציאת בן זוג, ועל כן פיתחה "
    "אובססיה משונה לעוגיות ולאמנות כעורה. בעלה המיועד הוא דני, גם הוא בעל עסק מצליח - חצי "
    "פרסי אגב - שצפה ככל הנראה בסרט אחד בחיים שלו' ומאז לא מפסיק לצטט את אותה השורה ממנו, "
    "שקשורה באושר שיותר כיף לחלוק או משהו. היות והסרט יצא לפני עשור וחצי, אין בעיה לספיילר "
    "לכם את \"עד קצה העולם\" ולגלות שהגיבור הראשי בו, שכל מבוקשו היה להתרחק מהאנושות, מת בסוף "
    "- פחות מבדידות ומחוסר יכולת לחלוק אושר, כמו בקרב עם איתני הטבע. בינתיים, במפקדת חתונמי, "
    "דני, יעל ושיער מלהגים על אודות קשררררים ומררררחק ודברררים מרררגשים, ויתר מילים שדני "
    "אומררר כדי לדגמן את המבטא הלחלוטין מומצא שלו, שגם עשר עונות קדימה לא נתרגל אליו (או נקנה "
    "אותו כאותנטי). הם ממשיכים לדבר על שני מיועדי החיתון שלהם כמו היו צמד כלבי קוקר ספנייל "
    "מוכנים להרביה, בעודם רוכנים על שולחן עתידני ובו תמונות של הצמד. כשהמצלמות כבות, אגב, הוא "
    "לגמרי הופך לשולחן כדורגל ביתי ודני כמעט תמיד מביס את שיער, אולי כי מאפיין בולט שלה מסתיר "
    "לה את טווח הראייה. אחרי חפירררה מארץ החפירררות, הם מחליטים שהשניים מספיק פררררסים כדי "
    "שזה יעבוד ביניהם. אמה של שני מתנגדת בהתחלה אבל לא להרבה זמן, כי אף אחד עדיין לא נתן פייט "
    "בקטגוריית \"המשפחה המורידה\" לזו של קארין. ובהזדמנות זו נציין שהיעדרו של אח של קארין "
    "משולה להחלטה לפטר את צ'רלי שין מ\"שני גברים וחצי\". הכל פשוט מרגיש סתמי בלעדיו. אולי אם "
    "הזקן שלו היה פחות צרפתי ויותר, לא יודע - פרסי, הוא היה משתלב בפרק הזה בטבעיות. אמא של "
    "שני לא רוצה להצטלם ל\"חתונמי\" אבל נכנעת, ובסופו של דבר משחקת את המשחק היטב, ממש כמו "
    "צוות המשרתות שמקיפות את בתה בימים שלפני החתונה, ושמספרות לה על הקשרים ארוכי הטווח שלהן "
    "עם בעלים שנשאו אותן לנשים כשהיו בנות 12. במשפחה של דני מקווים בשבילו שמדובר במישהי "
    "\"שחומה\", ומוסיפים להשתמש במילה כאילו השנה אינה 2021 וקריירות שלמות אינן נמחקות בגלל "
    "דברים כאלה. לילה לפני האירוע המרגש, החתן מעניק לכלה תרבית חיידקים, סליחה, צמחים בצנצנת "
    "שרקח בעצמו, בעוד היא מעבירה לו שרשרת שרכשה בבומבמלה. החתונה, תסביר לנו מפיקת האירוע, "
    "מיועדת לחובבי טבע וצמחים, ועל כן היא תחליט להביא צמחייה רבה ולדחוף אותה אל אולם שהוא "
    "למעשה האנגר תעשייתי ענק ולא, נניח, לקיים את המסיבה בגן אירועים. דני ימחזר את החליפה של "
    "בן מהצמד בן ומנור (היכן אתה, בן? מצמץ פעמיים אם אתה במצוקה), שני תפזז את דרכה לחופה "
    "בצעדי ריקוד פרסיים כי היא פרסייה, ולאורך הערב נחזה בכלה שמשחקת אותה קול ובחתן בהתקף "
    "היפרוונטילציה. את הערב הם יסיימו מנשנשים להם טופו, בעוד דני מתחיל לעכל את העובדה שב-42 "
    "הימים הקרובים הוא ייאלץ לוותר על אוכל כמקור נחמה או עונג, ויסתפק במזון כאמצעי הישרדותי "
    "בלבד. זה הזמן להזכיר שבסרט האהוב על דני, הגיבור הראשי צד ואוכל ארנבת. לפחות הוא יוכל "
    "להתבאס על אוכל בירח הדבש שלהם, שיתרחש בסיישל. זוג שלא זכה לצאת את גבולות הארץ וחווה ירח "
    "דבש קצת יותר צנוע הוא קארין ואיתמר. אבל זה ממש בסדר, מה זה סיישל? חופים מרהיבים וצבי "
    "ענק אל מול סדנת קרמיקה בלוקיישן, שגם ההפקה לא רוצה לספר לכם איפה הוא נמצא מחמת "
    "שגרתיותו. קארין מתוסכלת שהקערה שלה לא מדויקת, איתמר מגלה עניין רב מדי בחמר, וקארין "
    "מחליטה לעקוץ אותו במסווה של ניתוח פסיכולוגי. \"היית ילד שמן\", היא אומרת לו. \"בגלל זה "
    "חשוב לך להיות מארח. כי היית שמן. ודחוי. בגלל זה אתה סאקר של אהבה. אני נותנת לך לעשות את "
    "הקטע שלך, יור ת'ינג וזה, אפילו זזה אחורה כדי לאפשר לך. אבל דע לך שבינך ובין גור כלבלבים "
    "בקופסת קרטון, שמתחרה על נדל\"ן בליבו של מאמץ חיית המחמד הפוטנציאלי, יש לא מעט מן "
    "המשותף. ואני גם קצת זזה אחורה כי אין לי ספייס פה. אתה יודע, כי היית ילד שמן\". איתמר "
    "פחות נלהב מהניתוח שמעניקה לו אשתו הטרייה, מסתגר ולא מסוגל להביא את עצמו אפילו לחפש שיר "
    "של התקווה 6 ברדיו, ככה בשביל המצב רוח. משסיימה להוציא לו את הרוח מהמפרשים, פונה קארין "
    "לפייס את בעלה באמצעות בוסה קרה יותר מנשיקת מוות של מפיוזו. איתמר יסכם בהמשך שהשניים "
    "צלחו יחד ריב באורך 4 דקות."
)

PROMPT_TMPL = (
    "\n    אתה מומחה לסיכום טקסטים. סכם את הטקסט הבא בעברית באורך של 125 עד 175 מילים, "
    "תוך התמקדות ברעיונות המרכזיים בלבד.\n\n"
    "    <תחילת הטקסט לסיכום>\n    {article}\n    <סוף הטקסט לסיכום>\n\n    סיכום:\n    "
)


def classify(summary):
    s = summary
    karin_itamar_seychelles = bool(re.search(r"קארין ואיתמר.{0,40}סיישל|סיישל.{0,40}קארין ואיתמר", s))
    shani_danny_seychelles = bool(re.search(r"שני ודני.{0,40}סיישל|סיישל.{0,40}שני ודני|דני.{0,40}סיישל", s))
    mentions_seychelles_at_all = "סיישל" in s
    if karin_itamar_seychelles:
        return "ERROR (real reversal reproduced)"
    if shani_danny_seychelles:
        return "correct"
    if mentions_seychelles_at_all:
        return "ambiguous (mentions Seychelles, unclear attribution)"
    return "avoidance (no honeymoon-destination claim)"


def main():
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float32 if device != "cuda" else torch.bfloat16,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model.eval()

    prompt = PROMPT_TMPL.format(article=PREMISE)
    encoded = tokenizer(prompt, return_tensors="pt").to(device)

    torch.manual_seed(0)
    n = 10
    counts = {}
    for i in range(n):
        with torch.no_grad():
            generated_ids = model.generate(
                **encoded, max_new_tokens=400, do_sample=True, temperature=0.1, top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        split_marker = "<סוף הטקסט לסיכום>"
        summary_part = decoded.split(split_marker)[-1].strip() if split_marker in decoded else decoded.strip()
        summary_part = re.sub(r"\[/?INST\]", "", summary_part).strip()
        verdict = classify(summary_part)
        counts[verdict] = counts.get(verdict, 0) + 1
        print(f"trial {i}: {verdict}  ({len(summary_part)} chars)", flush=True)
        print(f"  snippet: ...{summary_part[max(0, summary_part.find('סיישל')-80):summary_part.find('סיישל')+40]}..."
              if "סיישל" in summary_part else "  (no 'סיישל' mention)", flush=True)

    print("\n=== Step 0 reproducibility gate result ===")
    for k, v in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {k}: {v}/{n}")


if __name__ == "__main__":
    main()
