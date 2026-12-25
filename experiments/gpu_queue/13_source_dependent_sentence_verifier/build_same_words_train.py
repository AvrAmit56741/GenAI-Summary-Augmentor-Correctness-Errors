"""Same-words TRAINING items: four-row items in which the two evidence passages hold the same words and only who-did-what
differs, so matching words between sentence and evidence cannot solve them. Template-made, no article text.
They are kept apart from the role-swap TEST (build_role_swap_test.py): other sentence frames and no shared name, verb,
object or city (checked below). Writes three training files (the injected training data plus these items):
  evq_train_swap.csv    all six kinds
  evq_train_swap_a.csv  only agent_patient, negation, tense      -> the test kinds gender_pronoun, direction_prefix, number are unseen
  evq_train_swap_b.csv  only gender_pronoun, direction_prefix, number -> the other three test kinds are unseen
Run in the data folder after build_role_swap_test.py. N_PER_KIND (default 100) items per kind."""
import os, re, random, itertools, pandas as pd
N = int(os.environ.get("N_PER_KIND", "100")); rnd = random.Random(0)
M = ["משה", "דוד", "יעקב", "אלון", "עידו", "תומר", "אורי", "ברק", "שחר", "יואב", "ניר", "אלעד"]
F = ["רחל", "לאה", "מאיה", "ליאת", "אורית", "ענת", "גלית", "קרן", "סיגל", "אפרת"]
OPEN = ["לפי הפרסום,", "בסוף החודש", "לדברי הדובר,", "בחודש שעבר", "על פי ההודעה,", "בתחילת השנה"]
VT = ["ביקר", "שיבח", "הזמין", "פיטר", "מינה", "הביס", "חקר", "שכנע", "האשים", "בירך", "הדריך", "ייצג"]
VEH = [("המטוס", "טס"), ("המשאית", "נסעה"), ("האוטובוס", "נסע"), ("הספינה", "הפליגה"), ("השיירה", "נסעה"), ("הקבוצה", "עברה")]
CITY = ["ירושלים", "חולון", "רעננה", "הרצליה", "נצרת", "קצרין", "מודיעין", "לוד", "יבנה", "שדרות", "אופקים", "טירה", "סחנין", "גדרה"]
VG = [("שלח", "שלחה"), ("כתב", "כתבה"), ("מכר", "מכרה"), ("הגיש", "הגישה"), ("איבד", "איבדה"), ("מצא", "מצאה"), ("קנה", "קנתה"), ("הציג", "הציגה")]
OBJ = ["המאמר", "הנאום", "הרכב", "הציור", "השיר", "התקציב", "התצלום", "המכרז", "הפסל", "הסרט"]
VN = ["הגיע לדיון", "השתתף בסיור", "אישר את התוכנית", "תמך בהצעה", "נכח בטקס", "ענה לשאלות", "הצביע בעד החוק", "פרש מהמרוץ"]
BUT = ["אבל", "אך"]
VNUM = [("שילם", "שקלים"), ("הבקיע", "שערים"), ("מכר", "כרטיסים"), ("אסף", "חתימות"), ("רץ", "קילומטרים"), ("גייס", "מתנדבים")]
EVV = [("נפתחה", "תיפתח", ["התערוכה", "החנות", "הספרייה", "המסעדה"]), ("נערכה", "תיערך", ["התחרות", "הוועידה", "ההגרלה", "הסדנה"]), ("נסגרה", "תיסגר", ["הקופה", "ההרשמה", "המרפאה", "הגלריה"]),
       ("הסתיימה", "תסתיים", ["העבודה", "החקירה", "השביתה", "העונה"]), ("הוצגה", "תוצג", ["התוכנית", "ההצעה", "המסקנה", "היצירה"]), ("הושלמה", "תושלם", ["הסקירה", "הבנייה", "העסקה", "ההעברה"])]
EV = [(n, p, f) for p, f, ns in EVV for n in ns]
WHEN = [("לפני יומיים", "בעוד יומיים"), ("לפני חודש", "בעוד חודש"), ("בשנה שעברה", "בשנה הבאה")]
def agent_patient():
    a, b = rnd.sample(M, 2); v = rnd.choice(VT); o = rnd.choice(OPEN)
    return f"{o} {a} {v} את {b}.", f"{o} {b} {v} את {a}.", f"{a} {v} את {b}.", f"{b} {v} את {a}."
def direction_prefix():
    (s, v), (x, y) = rnd.choice(VEH), rnd.sample(CITY, 2)
    if rnd.random() < .5: return f"{s} {v} מ{x} ל{y}.", f"{s} {v} מ{y} ל{x}.", f"{s} {v} ל{y}.", f"{s} {v} ל{x}."      # the sentence states the destination
    return f"{s} {v} מ{x} ל{y}.", f"{s} {v} מ{y} ל{x}.", f"{s} {v} מ{x}.", f"{s} {v} מ{y}."                                 # or the origin (with the destination alone a model learns "the city after 'to'")
def gender_pronoun():
    m, f, (vm, vf), (o1, o2) = rnd.choice(M), rnd.choice(F), rnd.choice(VG), rnd.sample(OBJ, 2)
    return f"{m} {vm} את {o1} ו{f} {vf} את {o2}.", f"{m} {vm} את {o2} ו{f} {vf} את {o1}.", f"הוא {vm} את {o1}.", f"היא {vf} את {o1}."
def negation():
    a, b = rnd.sample(M, 2); v = rnd.choice(VN); c = rnd.choice(BUT); w = v.split()[0]
    return f"{a} {v} {c} {b} לא {w}.", f"{b} {v} {c} {a} לא {w}.", f"{a} {v}.", f"{b} {v}."
def number():
    a, b = rnd.sample(M, 2); (v, u) = rnd.choice(VNUM); n1, n2 = rnd.sample(range(2, 60), 2)
    return f"{a} {v} {n1} {u} ו{b} {v} {n2} {u}.", f"{a} {v} {n2} {u} ו{b} {v} {n1} {u}.", f"{a} {v} {n1} {u}.", f"{a} {v} {n2} {u}."
def tense():
    v = rnd.choice(sorted({e[1] for e in EV})); (n1, p, fu), (n2, _, _) = rnd.sample([e for e in EV if e[1] == v], 2); (wp, wf) = rnd.choice(WHEN)
    return f"{n1} {p} {wp} ו{n2} {fu} {wf}.", f"{n1} {fu} {wf} ו{n2} {p} {wp}.", f"{n1} {p}.", f"{n1} {fu}."
KINDS = dict(agent_patient=agent_patient, direction_prefix=direction_prefix, gender_pronoun=gender_pronoun, negation=negation, number=number, tense=tense)
rows = []
for k, fn in KINDS.items():
    seen = set()
    for _ in range(200 * N):      # a kind with fewer than N distinct items gives what it has
        if len(seen) >= N: break
        t = fn()
        if rnd.random() < .5: t = (t[1], t[0], t[3], t[2])       # either passage can be the "original"
        seen.add(t)
    rows += [(k,) + t for t in sorted(seen)]
sw = pd.DataFrame(rows, columns=["kind", "E", "E_cf", "s_plus", "s_minus"])
W = lambda t: set(re.findall(r"[\u0590-\u05ff]+", t)); PRE = "מלבוה"
if os.path.exists("role_swap_test.csv"):      # nothing of the test's names, verbs, objects or cities, and no test sentence
    te = pd.read_csv("role_swap_test.csv"); FUNC = W("את על לא הוא היא לו לה ו של עם היה הייתה אתמול מחר בשבוע שעבר לפי הדיווח ואילו קיבל קיבלה קולות חתם הראשונה השנייה יצאה והגיעה נמסר")
    strip = lambda w: w[1:] if len(w) > 3 and w[0] in PRE else w
    tw = {strip(w) for c in ("E", "E_cf", "s_plus", "s_minus") for t in te[c] for w in W(t)} - FUNC
    mine = {strip(w) for c in ("E", "E_cf", "s_plus", "s_minus") for t in sw[c] for w in W(t)}
    print("content words shared with the role-swap test:", sorted(mine & tw)); assert not (mine & tw), "the training items share content words with the test"
    assert not (set(sw.s_plus) | set(sw.s_minus)) & (set(te.s_plus) | set(te.s_minus))
tr = pd.read_csv("evq_train.csv"); p0 = int(tr.pid.max()) + 1
add = pd.DataFrame(dict(pid=range(p0, p0 + len(sw)), doc_id=[f"same-words-{i}" for i in range(len(sw))], s_plus=sw.s_plus, s_minus=sw.s_minus, E=sw.E, E_minus=sw.E, fold=-1, fid=-1, family="same_words_" + sw.kind, k="same_words", E_cf=sw.E_cf))[list(tr.columns)]
A = ["agent_patient", "negation", "tense"]
for name, keep in (("evq_train_swap.csv", list(KINDS)), ("evq_train_swap_a.csv", A), ("evq_train_swap_b.csv", [k for k in KINDS if k not in A])):
    out = pd.concat([tr, add[add.family.str.replace("same_words_", "").isin(keep)]], ignore_index=True); out.to_csv(name, index=False)
    print(name, "rows", len(out), "| same-words items", int(out.family.astype(str).str.startswith("same_words_").sum()), "kinds", keep)
sw.groupby("kind").head(2).to_csv("same_words_train_sample.csv", index=False)
