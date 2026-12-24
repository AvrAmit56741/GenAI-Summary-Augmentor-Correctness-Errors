"""Annotation page: one sentence of a real LLM summary against its article (screened real errors plus control sentences, blind).

Reads   docs/research_leads/human_annotation_real_errors_416/items.csv, articles.csv and guidelines_he.md   (never the key file)
Writes  <answers dir>/answers_<annotator code>.csv after every change
        answers dir = $ANNOTATION_ANSWERS_DIR, default docs/research_leads/human_annotation_real_errors_416/answers
Access  if $ANNOTATION_ACCESS_CODE (or st.secrets["ANNOTATION_ACCESS_CODE"]) is set, the page asks for it first
AI help optional: a button sends the article and the sentence to a Gemini model through OpenRouter and shows where to look and the
        answers the model suggests; a second button fills the form with them after the annotator has checked them. One attempt per
        press, output capped. Needs $OPENROUTER_API_KEY (or the repository's .env). $ANNOTATION_AI_MODEL (default
        google/gemini-4-carbon). $ANNOTATION_AI_HINT=0 hides the buttons (use it for the independent second annotator).
        The answers file records ai_hint_used and ai_suggestion_accepted; suggestions are kept in <answers dir>/ai_hints.json.
Run alone:   streamlit run "summary_augmentation/pages/6_📝_Human_Annotation_Real_Errors_Screened.py"
"""
import html
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime

import pandas as pd
import streamlit as st

try:                      # the system's certificates (needed behind a corporate proxy); optional
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PKG = os.path.join(REPO, "docs", "research_leads", "human_annotation_real_errors_416")
ANSWERS_DIR = os.environ.get("ANNOTATION_ANSWERS_DIR", os.path.join(PKG, "answers"))
VERDICT = {"יש שגיאה עובדתית": "factual_error", "אין שגיאה": "no_error", "שיבוש לשוני בלבד (העובדה נכונה)": "language_only", "לא ניתן לקבוע": "cannot_tell"}
FAMILY = {      # code: (Hebrew name, what changed in the words)
    "verb_gender_swap": ("מין הפועל", "מין הפועל השתנה (הלך / הלכה) וכך השתנה מי פעל"),
    "noun_gender_swap": ("מין שם העצם או התואר", "מין של שם עצם או תואר השתנה"),
    "homographic_gender_errors": ("מין בצורה דו־משמעית", "טעות מין שנובעת מכתיב לא מנוקד שנקרא בשתי דרכים"),
    "subject_verb_person_mismatch": ("גוף או מספר של הפועל", "גוף או מספר הפועל אינו תואם את הנושא"),
    "pronoun_reference_errors": ("כינוי גוף או קניין", "כינוי גוף או סיומת קניין מפנים לאדם או לדבר הלא נכון"),
    "verb_tense_swap": ("זמן הפועל", "הזמן השתנה (עבר / הווה / עתיד), וכך מתי או אם הדבר קרה"),
    "hebrew_root_pattern_confusion": ("שורש או משקל", "מילה הוחלפה במילה משורש או ממשקל אחר, והמשמעות השתנתה"),
    "verb_template_agency_reversal": ("בניין (מי עשה למי)", "שינוי בניין הפך את מי שעשה את הפעולה (חשף / נחשף, פעיל / סביל)"),
    "construct_state_confusion": ("סמיכות", "סמיכות פורקה, אוחדה או חוברה לא נכון, וכך השתנה השיוך"),
    "morphological_connective_confusion": ("מילית קישור", "מילית קישור השתנתה (ש / ו / כש / מ), והקשר הלוגי השתנה"),
    "directional_preposition_swap": ("מילת יחס או כיוון", "מילת יחס השתנתה (מ / ל / על / ב), והמקום או הכיוון השתנו"),
    "specificity_shift_errors": ("כללי מול מסוים", "דבר כללי הפך למסוים או להפך (יידוע, קניין, היקף)"),
    "idiom_collocation_corruption": ("ניב או צירוף קבוע", "ניב או צירוף קבוע שונה כך שמשמעותו השתנתה"),
    "impersonal_to_personal_verb_errors": ("סתמי שיוחס לאדם", "אמירה סתמית או כללית יוחסה לגורם מסוים"),
    "incremental_temporal_state_mutations": ("שלב בתהליך", "המצב או השלב של תהליך לאורך זמן דווח לא נכון"),
    "evidentiality_source_attribution_collapse": ("טענה שהפכה לעובדה", "דבר שדווח, נטען או סויג הוצג כעובדה, או שהייחוס לדובר אבד"),
    "double_verb_dependency_errors": ("תלות בין שני פעלים", "קשר שגוי בין שני פעלים (מי מתכוון, מי מבצע)"),
    "sentence_negation": ("שלילה", "שלילה נוספה או הוסרה"),
    "number_swap": ("מספר או כמות", "מספר, ספירה או כמות השתנו"),
    "measure_unit_swap": ("יחידת מידה", "יחידת מידה השתנתה"),
    "entity_person_swap": ("אדם", "אדם הוחלף באדם אחר, או שני אנשים אוחדו"),
    "entity_location_swap": ("מקום", "מקום הוחלף או הוכלל לא נכון"),
    "entity_organization_swap": ("ארגון", "ארגון הוחלף בארגון אחר"),
    "entity_date_swap": ("תאריך או זמן", "תאריך או זמן הוחלפו"),
    "entity_title_swap": ("תואר או תפקיד", "תואר, תפקיד או מקצוע הוחלפו"),
    "entity_event_swap": ("אירוע", "אירוע הוחלף באירוע אחר"),
    "other": ("שגיאה עובדתית אחרת", "אף אחד מהסוגים: למשל תוכן שהומצא"),
}
FAM_LABEL = {k: f"{v[0]}: {v[1]}" for k, v in FAMILY.items()}
FAM_BACK = {v: k for k, v in FAM_LABEL.items()}
CONF = ["1", "2", "3"]
COLUMNS = ["item_id", "verdict", "family", "wrong_words", "confidence", "comment", "saved_at", "ai_hint_used", "ai_suggestion_accepted"]
AI_ON = os.environ.get("ANNOTATION_AI_HINT", "1") != "0"
AI_MODEL = os.environ.get("ANNOTATION_AI_MODEL", "google/gemini-4-carbon")
AI_PROMPT = """את/ה עוזר/ת למתייג/ת אנושי/ת שבודק/ת משפט אחד מסיכום מול הכתבה. המתייג/ת בודק/ת את ההצעה שלך מול הכתבה ומחליט/ה לבד.
"שגיאה עובדתית": המשפט אומר דבר שהכתבה סותרת או שאינו נובע ממנה. טעות לשון שאינה משנה את העובדה אינה שגיאה עובדתית.

החזר/החזירי אובייקט JSON בלבד עם המפתחות:
"where": ציטוט מדויק מהכתבה (משפט אחד או שניים) שהכי נוגע למשפט.
"attention": בעברית, מה לבדוק במשפט מול הכתבה (פרט אחד או שניים).
"verdict": אחד מ: "factual_error", "no_error", "language_only", "cannot_tell".
"family": אם verdict הוא factual_error, אחד מהסוגים שלהלן (מה השתנה במילים); אחרת "none".
"wrong_words": המילים השגויות מתוך המשפט, או מחרוזת ריקה.
"confidence": "1", "2" או "3".
"reason": בעברית, משפט אחד או שניים.

סוגים:
{families}

כתבה:
{article}

הטקסט שקודם למשפט בסיכום:
{before}

המשפט לבדיקה:
{sentence}"""

try:
    st.set_page_config(page_title="תיוג: משפט מסיכום מול הכתבה", layout="wide", page_icon="📝")
except Exception:      # already set when the page is opened inside the multi-page app
    pass
st.markdown("""<style>
.block-container, .stMarkdown, .stRadio, .stTextInput, .stTextArea, .stExpander, .stAlert, .stSelectbox { direction: rtl; text-align: right; }
.ann-box { direction: rtl; text-align: right; padding: 12px 16px; border-radius: 8px; border: 1px solid rgba(128,128,128,0.45); line-height: 1.9; font-size: 1.05rem; margin-bottom: 10px; }
.ann-article { max-height: 420px; overflow-y: auto; }
.ann-sentence { font-size: 1.2rem; border-width: 2px; }
.ann-label { font-weight: 700; margin: 6px 0 4px 0; }
.ann-muted { opacity: 0.75; }
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_items():
    d = pd.read_csv(os.path.join(PKG, "items.csv"), encoding="utf-8-sig", dtype=str).fillna("")
    a = pd.read_csv(os.path.join(PKG, "articles.csv"), encoding="utf-8-sig", dtype=str).fillna("")
    return d, dict(zip(a.doc_id, a.article))


@st.cache_data
def load_guidelines():
    return open(os.path.join(PKG, "guidelines_he.md"), encoding="utf-8").read()


def answers_path(code):
    return os.path.join(ANSWERS_DIR, f"answers_{code}.csv")


def load_answers(code):
    p = answers_path(code)
    if not os.path.exists(p):
        return {}
    d = pd.read_csv(p, encoding="utf-8-sig", dtype=str).fillna("")
    return {r["item_id"]: {c: r.get(c, "") for c in COLUMNS[1:]} for r in d.to_dict("records")}


def save_answers(code, answers, item_ids):
    os.makedirs(ANSWERS_DIR, exist_ok=True)
    rows = [dict(item_id=i, **answers[i]) for i in item_ids if i in answers]
    tmp = answers_path(code) + ".tmp"
    pd.DataFrame(rows, columns=COLUMNS).to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, answers_path(code))      # a half-written file never replaces a good one


def complete(a):
    return bool(a) and bool(a.get("verdict")) and bool(a.get("confidence")) and (a.get("verdict") != "factual_error" or bool(a.get("family")))


def openrouter_key():
    key = os.environ.get("OPENROUTER_API_KEY", "")
    env = os.path.join(REPO, ".env")
    if not key and os.path.exists(env):
        for line in open(env, encoding="utf-8"):
            if line.strip().startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def hints_path():
    return os.path.join(ANSWERS_DIR, "ai_hints.json")


def load_hints():
    try:
        return json.load(open(hints_path(), encoding="utf-8"))
    except Exception:
        return {}


def ai_hint(item_id, article, before, sentence, force=False):
    """(entry, error). One request per press, no automatic retry, output capped, so a press costs a few cents at most."""
    hints = load_hints()
    old = hints.get(item_id, {})
    if old.get("model") == AI_MODEL and "suggestion" in old and not force:
        return old, ""
    key = openrouter_key()
    if not key:
        return {}, "לא הוגדר מפתח OpenRouter (OPENROUTER_API_KEY)."
    keys = ["where", "attention", "verdict", "family", "wrong_words", "confidence", "reason"]
    enum = {"verdict": list(VERDICT.values()), "family": list(FAMILY) + ["none"], "confidence": CONF}
    schema = {"type": "object", "additionalProperties": False, "required": keys,
              "properties": {k: ({"type": "string", "enum": enum[k]} if k in enum else {"type": "string"}) for k in keys}}
    prompt = AI_PROMPT.format(families="\n".join(f"- {k}: {v[1]}" for k, v in FAMILY.items()), article=article[:24000], before=before[-600:] or "(אין)", sentence=sentence)
    body = json.dumps({"model": AI_MODEL, "temperature": 0.8 if force else 0, "max_tokens": 3000, "reasoning": {"effort": "low"},
                       "response_format": {"type": "json_schema", "json_schema": {"name": "hint", "strict": True, "schema": schema}},
                       "messages": [{"role": "user", "content": prompt}]}).encode("utf-8")
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "annotation-hint"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read().decode("utf-8"))
        raw = (out["choices"][0]["message"].get("content") or "").strip()
        d = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception:
            pass
        return {}, f"הבקשה נכשלה (HTTP {e.code}). {detail.split('Manage it')[0].split('Contact')[0].strip()[:160]}"
    except Exception as e:
        return {}, f"לא התקבלה תשובה תקינה מהמודל ({type(e).__name__}). אפשר לנסות שוב."
    sug = {"verdict": d.get("verdict", ""), "family": d.get("family", "") if d.get("family") in FAMILY else "",
           "wrong_words": str(d.get("wrong_words", "")).strip(), "confidence": str(d.get("confidence", ""))}
    entry = {"model": AI_MODEL, "text": f"1. **היכן לבדוק:** {str(d.get('where', '')).strip()}\n2. **על מה לשים לב:** {str(d.get('attention', '')).strip()}",
             "suggestion": sug, "reason": str(d.get("reason", "")).strip(), "asked_at": datetime.now().isoformat(timespec="seconds")}
    hints = load_hints()
    before_e = hints.get(item_id, {})
    if "suggestion" in before_e:
        entry["earlier"] = before_e.get("earlier", []) + [{k: before_e.get(k) for k in ("text", "suggestion", "reason", "asked_at")}]
    hints[item_id] = entry
    os.makedirs(ANSWERS_DIR, exist_ok=True)
    tmp = hints_path() + ".tmp"
    json.dump(hints, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, hints_path())
    return entry, ""


def required_access_code():
    code = os.environ.get("ANNOTATION_ACCESS_CODE", "")
    if not code:
        try:
            code = st.secrets.get("ANNOTATION_ACCESS_CODE", "")
        except Exception:
            code = ""
    return str(code)


st.title("📝 תיוג: משפט מסיכום מול הכתבה")
if not os.path.exists(os.path.join(PKG, "items.csv")):
    st.error("items.csv is missing. Run docs/research_leads/human_annotation_real_errors_416/build_package.py")
    st.stop()
items, articles = load_items()
ids = list(items.item_id)

# ---- sign in
need = required_access_code()
if "ann2_code" not in st.session_state:
    st.markdown("הזינו את קוד המתייג שקיבלתם מהחוקרים. עם אותו קוד אפשר לחזור ולהמשיך מאותה נקודה.")
    code = st.text_input("קוד מתייג (אותיות לטיניות, ספרות, מקף)", key="ann2_code_input")
    access = st.text_input("קוד גישה", type="password", key="ann2_access_input") if need else ""
    if st.button("כניסה", type="primary"):
        code = code.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", code):
            st.error("קוד המתייג צריך להכיל רק אותיות לטיניות, ספרות, מקף או קו תחתון (עד 24 תווים).")
        elif need and access != need:
            st.error("קוד הגישה שגוי.")
        else:
            st.session_state.ann2_code = code
            st.session_state.ann2_answers = load_answers(code)
            st.session_state.ann2_pos = next((n for n, i in enumerate(ids) if not complete(st.session_state.ann2_answers.get(i))), 0)
            st.rerun()
    with st.expander("הנחיות התיוג", expanded=True):
        st.markdown(load_guidelines())
    st.stop()

code = st.session_state.ann2_code
answers = st.session_state.ann2_answers
pos = min(max(int(st.session_state.get("ann2_pos", 0)), 0), len(ids) - 1)
row = items.iloc[pos]
iid = row.item_id
article = articles.get(row.doc_id, "")
n_done = sum(complete(answers.get(i)) for i in ids)
K_V, K_F, K_W, K_C, K_M = f"a2_verdict_{iid}", f"a2_family_{iid}", f"a2_words_{iid}", f"a2_conf_{iid}", f"a2_comment_{iid}"


def collect():
    """Read the widgets of the current item into the answers and save them."""
    old = answers.get(iid, {})
    v = VERDICT.get(st.session_state.get(K_V) or "", "")
    a = {"verdict": v, "family": FAM_BACK.get(st.session_state.get(K_F) or "", "") if v == "factual_error" else "",
         "wrong_words": (st.session_state.get(K_W) or "").strip(), "confidence": st.session_state.get(K_C) or "",
         "comment": (st.session_state.get(K_M) or "").strip(),
         "ai_hint_used": "yes" if st.session_state.get(f"a2_ai_{iid}") or old.get("ai_hint_used") == "yes" else "",
         "ai_suggestion_accepted": "yes" if st.session_state.get(f"a2_ai_acc_{iid}") or old.get("ai_suggestion_accepted") == "yes" else ""}
    if any(a.values()) or old:
        if {k: old.get(k, "") for k in a} != a:
            a["saved_at"] = datetime.now().isoformat(timespec="seconds")
            answers[iid] = a
            save_answers(code, answers, ids)


def ask_ai():
    """Only marks the request; the call runs at the end of the script, so the page stays visible meanwhile."""
    st.session_state["a2_ai_pending"] = (iid, bool((st.session_state.get(f"a2_ai_entry_{iid}") or {}).get("suggestion")))


def run_pending_ai(slot):
    pend = st.session_state.get("a2_ai_pending")
    if not pend or pend[0] != iid or slot is None:
        st.session_state.pop("a2_ai_pending", None)
        return
    with slot, st.spinner("⏳ ה-AI קורא את הכתבה ואת המשפט. זה לוקח כ-10 עד 30 שניות..."):
        entry, err = ai_hint(iid, article, row.summary_before, row.sentence, force=pend[1])
    st.session_state.pop("a2_ai_pending", None)
    if err and pend[1]:
        entry = st.session_state[f"a2_ai_entry_{iid}"]
    st.session_state[f"a2_ai_entry_{iid}"], st.session_state[f"a2_ai_err_{iid}"] = entry, err
    if entry:
        st.session_state[f"a2_ai_{iid}"] = True
        collect()
    st.rerun()


def accept_ai():
    """Fill the form with the model's suggested answers. The annotator can still change them."""
    sug = (st.session_state.get(f"a2_ai_entry_{iid}") or {}).get("suggestion", {})
    back = {v: k for k, v in VERDICT.items()}
    if sug.get("verdict") not in back:
        return
    st.session_state[K_V] = back[sug["verdict"]]
    if sug["verdict"] == "factual_error" and sug.get("family") in FAM_LABEL:
        st.session_state[K_F] = FAM_LABEL[sug["family"]]
    if sug.get("wrong_words"):
        st.session_state[K_W] = sug["wrong_words"]
    if sug.get("confidence") in CONF:
        st.session_state[K_C] = sug["confidence"]
    st.session_state[f"a2_ai_acc_{iid}"] = True
    collect()


def go(new_pos):
    collect()
    st.session_state.ann2_pos = min(max(new_pos, 0), len(ids) - 1)


# ---- header
c1, c2, c3 = st.columns([2, 5, 2])
c1.markdown(f"**מתייג:** `{code}`")
c2.progress(n_done / len(ids), text=f"הושלמו {n_done} מתוך {len(ids)}")
c3.markdown(f"**פריט {pos + 1} מתוך {len(ids)}** (`{iid}`)")
with st.expander("הנחיות התיוג"):
    st.markdown(load_guidelines())

# ---- the item
left, right = st.columns([1, 1])
with left:
    st.markdown("<div class='ann-label'>קטעים מוצעים מהכתבה <span class='ann-muted'>(נבחרו אוטומטית; ייתכן שאינם מספיקים)</span></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ann-box'>{html.escape(row.passage)}</div>", unsafe_allow_html=True)
    st.markdown("<div class='ann-label'>הכתבה המלאה</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ann-box ann-article'>{html.escape(article)}</div>", unsafe_allow_html=True)
with right:
    if row.summary_before:
        with st.expander("הטקסט שקודם למשפט בסיכום (להקשר בלבד)"):
            st.markdown(f"<div class='ann-box ann-muted'>{html.escape(row.summary_before)}</div>", unsafe_allow_html=True)
    st.markdown("<div class='ann-label'>המשפט לבדיקה</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ann-box ann-sentence'>{html.escape(row.sentence)}</div>", unsafe_allow_html=True)

    ai_slot = None
    if AI_ON:
        again = bool((st.session_state.get(f"a2_ai_entry_{iid}") or {}).get("suggestion"))
        st.button("🔄 לא מסכים/ה? הצעה חדשה מ-AI" if again else "💡 הכוונה והצעת תשובות מ-AI", on_click=ask_ai, key=f"a2_ai_btn_{iid}",
                  help="שולח את הכתבה ואת המשפט למודל Gemini. מוצג היכן לבדוק ומהן התשובות שהמודל מציע. ההחלטה שלכם.")
        ai_slot = st.empty()
        if answers.get(iid, {}).get("ai_hint_used") == "yes" and not st.session_state.get(f"a2_ai_entry_{iid}"):
            st.session_state[f"a2_ai_entry_{iid}"] = load_hints().get(iid, {})
        if st.session_state.get(f"a2_ai_err_{iid}"):
            st.error(st.session_state[f"a2_ai_err_{iid}"])
            st.session_state[f"a2_ai_err_{iid}"] = ""
        entry = st.session_state.get(f"a2_ai_entry_{iid}") or {}
        if entry.get("text"):
            st.info("**הכוונה מ-AI.** המודל יכול לטעות. בדקו בעצמכם מול הכתבה.\n\n" + entry["text"])
            sug = entry.get("suggestion", {})
            vb = {v: k for k, v in VERDICT.items()}
            if sug.get("verdict") in vb:
                fam = f"\n- סוג: **{FAMILY[sug['family']][0]}**" if sug.get("family") in FAMILY and sug["verdict"] == "factual_error" else ""
                ww = f"\n- המילים השגויות: **{sug['wrong_words']}**" if sug.get("wrong_words") else ""
                st.warning(f"**התשובות שה-AI מציע** (בדקו אותן מול הכתבה לפני שתקבלו):\n\n- **{vb[sug['verdict']]}**{fam}{ww}\n- ביטחון: **{sug.get('confidence', '')}**\n\n**נימוק:** {entry.get('reason', '')}")
                st.button("✅ בדקתי ואני מסכים/ה: מילוי התשובות לפי הצעת ה-AI", on_click=accept_ai, key=f"a2_ai_acc_btn_{iid}")
                if answers.get(iid, {}).get("ai_suggestion_accepted") == "yes":
                    st.caption("התשובות בפריט הזה מולאו לפי הצעת ה-AI. אפשר לשנות אותן.")

    saved = answers.get(iid, {})
    vb = {v: k for k, v in VERDICT.items()}
    for k, val in ((K_V, vb.get(saved.get("verdict", ""))), (K_F, FAM_LABEL.get(saved.get("family", ""))), (K_C, saved.get("confidence") or None)):
        if k not in st.session_state and val:
            st.session_state[k] = val
    st.radio("1. האם יש במשפט שגיאה עובדתית ביחס לכתבה?", list(VERDICT), index=None, key=K_V)
    if st.session_state.get(K_V) == "יש שגיאה עובדתית":
        st.selectbox("2. מה סוג השגיאה? (מה השתנה במילים)", list(FAM_LABEL.values()), index=None, key=K_F, placeholder="בחרו סוג")
    st.text_input("3. המילים השגויות במשפט (לא חובה)", value=saved.get("wrong_words", ""), key=K_W)
    st.radio("4. מידת הביטחון (1 נמוך, 3 גבוה)", CONF, index=None, key=K_C, horizontal=True)
    st.text_area("5. הערה (לא חובה)", value=saved.get("comment", ""), key=K_M, height=80)

# ---- navigation
missing = [n for n, i in enumerate(ids) if not complete(answers.get(i)) and n != pos]
b1, b2, b3, b4 = st.columns(4)
b1.button("→ הקודם", on_click=go, args=(pos - 1,), disabled=pos == 0, use_container_width=True)
b2.button("שמירה", on_click=go, args=(pos,), use_container_width=True)
b3.button("הבא ←", on_click=go, args=(pos + 1,), disabled=pos == len(ids) - 1, type="primary", use_container_width=True)
b4.button("לפריט הבא שלא הושלם", on_click=go, args=(missing[0] if missing else pos,), disabled=not missing, use_container_width=True)

if not complete(answers.get(iid)) and answers.get(iid):
    st.warning("בפריט הזה חסרות תשובות: שאלה 1, שאלה 4, ואם סימנתם שגיאה עובדתית גם שאלה 2.")
if n_done == len(ids):
    st.success("כל הפריטים הושלמו. הורידו את קובץ התשובות ושלחו אותו לחוקרים. תודה רבה!")

with st.sidebar:
    st.markdown(f"### {code}")
    st.markdown(f"הושלמו **{n_done}** מתוך **{len(ids)}**")
    jump = st.number_input("מעבר לפריט מספר", min_value=1, max_value=len(ids), value=pos + 1, step=1)
    st.button("מעבר", on_click=go, args=(int(jump) - 1,))
    out = pd.DataFrame([dict(item_id=i, **answers[i]) for i in ids if i in answers], columns=COLUMNS)
    st.download_button("הורדת קובץ התשובות", out.to_csv(index=False).encode("utf-8-sig"), file_name=f"answers_{code}.csv", mime="text/csv")
    if st.button("יציאה"):
        collect()
        for k in ("ann2_code", "ann2_answers", "ann2_pos"):
            st.session_state.pop(k, None)
        st.rerun()

run_pending_ai(ai_slot)      # last, after the whole page is drawn
