"""Role-swap test: four-row items in which the two evidence passages hold the SAME words and only who-did-what differs.
Matching words between the sentence and the evidence cannot solve it: every word of both sentences is in both passages
(direction items: the same words with the prefixes "from" and "to" exchanged). Hand-written templates, no article text.
Writes role_swap_test.csv (kind, E, E_cf, s_plus, s_minus): (E, s_plus) and (E_cf, s_minus) are supported, the other two are not."""
import itertools, re, pandas as pd
M = ["דני", "יוסי", "אבי", "רון", "גיל", "עומר", "איתי", "נדב"]; F = ["מיכל", "נועה", "רותי", "שירה", "יעל", "תמר", "דנה", "הילה"]
OBJ = [("המכתב", "התיק"), ("הפרס", "המסמך"), ("המפתח", "הדוח"), ("הצ'ק", "החוזה"), ("המכשיר", "הספר"), ("הכרטיס", "השעון"), ("המחשב", "הטלפון"), ("האישור", "הציוד")]
AG = [("תקף", "התוקף"), ("תבע", "התובע"), ("ניצח", "המנצח"), ("העסיק", "המעסיק"), ("ליווה", "המלווה"), ("אימן", "המאמן"), ("ראיין", "המראיין"), ("החליף", "המחליף")]
CITY = [("חיפה", "אילת"), ("טבריה", "אשדוד"), ("נתניה", "עכו"), ("צפת", "דימונה"), ("חדרה", "ערד"), ("רחובות", "נהריה"), ("עפולה", "אשקלון"), ("כרמיאל", "רמלה")]
DOC = ["ההסכם", "המכתב", "העצומה", "החוזה", "המסמך", "הצהרת הכוונות", "הפרוטוקול", "הערעור"]
NUM = [(3, 7), (12, 5), (40, 25), (8, 14), (150, 90), (6, 11), (30, 18), (2, 9)]
EVT = ["הישיבה", "הפגישה", "ההצבעה", "הבדיקה", "ההופעה", "ההרצאה", "הבחינה", "הפגנת המחאה"]
rows = []
for i in range(8):
    m, m2, f = M[i], M[(i + 3) % 8], F[i]; o1, o2 = OBJ[i]; v, ag = AG[i]; c1, c2 = CITY[i]; n1, n2 = NUM[i]; e = EVT[i]
    rows += [
        ("gender_pronoun", f"{m} קיבל את {o1} ו{f} קיבלה את {o2}.", f"{m} קיבל את {o2} ו{f} קיבלה את {o1}.", f"{o1} נמסר לו.", f"{o1} נמסר לה."),
        ("agent_patient", f"לפי הדיווח, {m} {v} את {m2} בשבוע שעבר.", f"לפי הדיווח, {m2} {v} את {m} בשבוע שעבר.", f"{ag} היה {m}.", f"{ag} היה {m2}."),
        ("direction_prefix", f"המשלחת יצאה מ{c1} והגיעה ל{c2}.", f"המשלחת יצאה מ{c2} והגיעה ל{c1}.", f"המשלחת יצאה מ{c1}.", f"המשלחת יצאה מ{c2}."),
        ("negation", f"{m} חתם על {DOC[i]} ואילו {m2} לא חתם.", f"{m2} חתם על {DOC[i]} ואילו {m} לא חתם.", f"{m} חתם על {DOC[i]}.", f"{m2} חתם על {DOC[i]}."),
        ("number", f"{m} קיבל {n1} קולות ו{m2} קיבל {n2} קולות.", f"{m} קיבל {n2} קולות ו{m2} קיבל {n1} קולות.", f"{m} קיבל {n1} קולות.", f"{m} קיבל {n2} קולות."),
        ("tense", f"{e} הראשונה התקיימה אתמול ו{e} השנייה תתקיים מחר.", f"{e} הראשונה תתקיים מחר ו{e} השנייה התקיימה אתמול.", f"{e} הראשונה התקיימה.", f"{e} הראשונה תתקיים."),
    ]
d = pd.DataFrame(rows, columns=["kind", "E", "E_cf", "s_plus", "s_minus"])
bag = lambda t: sorted(re.findall(r"\w+", t)); strip = lambda t: sorted(re.sub(r"\b[מלו](?=\w)", "", w) for w in re.findall(r"\w+", t))
for r in d.itertuples():
    assert r.E != r.E_cf and r.s_plus != r.s_minus
    assert bag(r.E) == bag(r.E_cf) or (r.kind in ("direction_prefix", "gender_pronoun", "tense") and strip(r.E) == strip(r.E_cf)), r      # the same words in both passages (up to an attached prefix)
d.to_csv("role_swap_test.csv", index=False); print("role-swap items", len(d), "| by kind", d.kind.value_counts().to_dict(), "| passages with exactly the same word list:", int(sum(bag(a) == bag(b) for a, b in zip(d.E, d.E_cf))))
