"""Misleading-overlap test: four-row items in which matching words favours the WRONG sentence.
The evidence states the fact in other words (a noun where the sentence has a verb) and adds a second fact, about someone or
something else, that holds the exact word of the unsupported sentence. So the unsupported sentence shares at least as many
words with the evidence as the supported one. Hand-written templates, no article text.
Writes misleading_overlap_test.csv (kind, E, E_cf, s_plus, s_minus): (E, s_plus) and (E_cf, s_minus) are supported."""
import re, pandas as pd
U = ["טל", "עדי", "יובל", "נועם", "לירון", "רוני", "חן", "שקד", "אביב", "ירדן", "שי", "מורן"]          # names used for women and men
M2 = ["גדי", "זיו", "רז", "עוז", "נתן", "בועז"]; F2 = ["יפעת", "מירב", "חגית", "אילנה", "ורד", "צביה"]
ROLE = [("פיקד על", "פיקדה על", "מפקד", "מפקדת", "המבצע", "התרגיל"), ("ניהל את", "ניהלה את", "מנהל", "מנהלת", "הפרויקט", "המחלקה"), ("ריכז את", "ריכזה את", "רכז", "רכזת", "הוועד", "הפורום"),
        ("ערך את", "ערכה את", "עורך", "עורכת", "העיתון", "המגזין"), ("ביים את", "ביימה את", "במאי", "במאית", "המחזמר", "הקליפ"), ("הוביל את", "הובילה את", "מוביל", "מובילת", "המשלחת", "הצוות")]
EVT = [("נחנך", "ייחנך", "חנוכת", "הגשר", "הכביש"), ("שודר", "ישודר", "שידור", "המופע", "הפסטיבל"), ("הושק", "יושק", "השקת", "המיזם", "האתר"),
       ("נחשף", "ייחשף", "חשיפת", "הדגם", "המתווה"), ("עודכן", "יעודכן", "עדכון", "הנוהל", "התקנון"), ("נבחן", "ייבחן", "בחינת", "המתחם", "המרכז")]
NUM = [("קיבל", "קולות", "הקולות"), ("צבר", "נקודות", "הנקודות"), ("תרם", "ספרים", "הספרים"), ("שתל", "עצים", "העצים"), ("צילם", "סרטונים", "הסרטונים"), ("תיקן", "מכשירים", "המכשירים")]
SIGN = [("חתם על ההסכם", "הוסיף את חתימתו להסכם", "סירב להוסיף את חתימתו להסכם"), ("התייצב לשימוע", "הופיע לשימוע", "נעדר מהשימוע"), ("קיבל את ההזמנה", "נענה להזמנה", "דחה את ההזמנה"),
        ("הודה באשמה", "נטל אחריות לאשמה", "הכחיש את האשמה"), ("פינה את הדירה", "עזב את הדירה", "נשאר בדירה"), ("חזר למשרד", "שב למשרד", "נשאר בבית")]
rows = []
for i in range(12):
    vm, vf, nm, nf, o1, o2 = ROLE[i % 6]; n = U[i]; m2, f2 = M2[i % 6], F2[(i + 2) % 6]
    rows.append(("gender", f"{n} היה {nm} {o1}. {f2} {vf} {o2}.", f"{n} הייתה {nf} {o1}. {m2} {vm} {o2}.", f"{n} {vm} {o1}.", f"{n} {vf} {o1}."))
    p, f, noun, a, b = EVT[i % 6]
    if i >= 6: a, b = b, a
    was, will = ("התקיים", "יתקיים") if noun in ("שידור", "עדכון") else ("התקיימה", "תתקיים")      # agreement with the action noun
    rows.append(("tense", f"{noun} {a} {was} בשבוע שעבר. {b} {f} בחודש הבא.", f"{noun} {a} {will} בשבוע הבא. {b} {p} בחודש שעבר.", f"{a} {p}.", f"{a} {f}."))
    v, u, ud = NUM[i % 6]; x, y = M2[i % 6], M2[(i + 1 + i // 6) % 6]; n1, n2 = 3 + 2 * i, 40 - 3 * i
    rows.append(("number", f"מספר {ud} של {x} עמד על {n1}. {y} {v} {n2} {u}.", f"מספר {ud} של {x} עמד על {n2}. {y} {v} {n1} {u}.", f"{x} {v} {n1} {u}.", f"{x} {v} {n2} {u}."))
    act, yes, no = SIGN[i % 6]; x, y = M2[(i + 3) % 6], M2[(i + 4 + i // 6) % 6]; w = act.split()[0]
    rows.append(("negation", f"{x} {yes}. {y} לא {act}.", f"{x} {no}. {y} {act}.", f"{x} {act}.", f"{x} לא {act}."))
d = pd.DataFrame(rows, columns=["kind", "E", "E_cf", "s_plus", "s_minus"]).drop_duplicates(); W = lambda t: re.findall(r"[\u0590-\u05ff]+|\d+", t)
ov = lambda E, s: sum(w in set(W(E)) for w in W(s)) / len(W(s))
right = [(ov(r.E, r.s_plus) > ov(r.E, r.s_minus)) + (ov(r.E_cf, r.s_minus) > ov(r.E_cf, r.s_plus)) for r in d.itertuples()]
wrong = [(ov(r.E, r.s_plus) < ov(r.E, r.s_minus)) + (ov(r.E_cf, r.s_minus) < ov(r.E_cf, r.s_plus)) for r in d.itertuples()]
assert sum(right) == 0, "word overlap must never favour the supported sentence"
d.to_csv("misleading_overlap_test.csv", index=False); print("misleading-overlap items", len(d), "| by kind", d.kind.value_counts().to_dict(), "| evidence sides where word overlap favours the unsupported sentence:", sum(wrong), "of", 2 * len(d), "(a tie in the rest)")
