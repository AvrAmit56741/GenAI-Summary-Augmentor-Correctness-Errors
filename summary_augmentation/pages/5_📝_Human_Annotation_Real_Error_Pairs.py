"""Annotation page: two versions of one summary sentence against the article (88 real LLM errors, blind).

Reads   docs/research_leads/human_annotation_88_pairs/items.csv and guidelines_he.md   (never the key file)
Writes  <answers dir>/answers_<annotator code>.csv after every change
        answers dir = $ANNOTATION_ANSWERS_DIR, default docs/research_leads/human_annotation_88_pairs/answers
Access  if $ANNOTATION_ACCESS_CODE (or st.secrets["ANNOTATION_ACCESS_CODE"]) is set, the page asks for it first
AI hint an optional button sends the article and the two sentences (in the blind order shown, never the key) to a Gemini
        model through OpenRouter and shows what to compare, plus the model's suggested answers. A second button fills the
        form with those suggested answers after the annotator has checked them; the annotator can still change them. It needs $OPENROUTER_API_KEY (or the
        repository's .env). Model: $ANNOTATION_AI_MODEL, default google/gemini-4-carbon. $ANNOTATION_AI_HINT=0 hides it.
        The answers file records for which items the hint was opened (column ai_hint_used) and for which the suggested
        answers were taken (column ai_suggestion_accepted); hints and suggestions are kept in
        <answers dir>/ai_hints.json so that every annotator sees the same text.
Run alone, without the other pages of the app:
        streamlit run "summary_augmentation/pages/5_📝_Human_Annotation_Real_Error_Pairs.py"
"""
import difflib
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
PKG = os.path.join(REPO, "docs", "research_leads", "human_annotation_88_pairs")
ANSWERS_DIR = os.environ.get("ANNOTATION_ANSWERS_DIR", os.path.join(PKG, "answers"))
SUPPORT = ["נתמך", "לא נתמך", "לא ניתן לקבוע"]
SUPPORT_CODE = {"נתמך": "supported", "לא נתמך": "not_supported", "לא ניתן לקבוע": "cannot_tell"}
YESNO = ["כן", "לא"]
YESNO_CODE = {"כן": "yes", "לא": "no"}
DIFF = ["דקדוקי (צורת המילה או מילת תפקוד)", "החלפת פרט (שם, מספר, תאריך, מקום, ארגון, תואר)", "אחר"]
DIFF_CODE = {DIFF[0]: "grammatical", DIFF[1]: "detail_swap", DIFF[2]: "other"}
CONF = ["1", "2", "3"]
FIELDS = ["sentence_1_supported", "sentence_2_supported", "meaning_differs", "difference_type", "confidence"]
OPTIONS = {"sentence_1_supported": (SUPPORT, SUPPORT_CODE), "sentence_2_supported": (SUPPORT, SUPPORT_CODE), "meaning_differs": (YESNO, YESNO_CODE),
           "difference_type": (DIFF, DIFF_CODE), "confidence": (CONF, {c: c for c in CONF})}
COLUMNS = ["item_id"] + FIELDS + ["comment", "saved_at", "ai_hint_used", "ai_suggestion_accepted"]
AI_ON = os.environ.get("ANNOTATION_AI_HINT", "1") != "0"
AI_MODEL = os.environ.get("ANNOTATION_AI_MODEL", "google/gemini-4-carbon")
AI_PROMPT = """את/ה עוזר/ת למתייג/ת אנושי/ת שבודק/ת שני נוסחים של משפט מסיכום מול כתבה. המתייג/ת בודק/ת את ההצעה שלך מול הכתבה ומחליט/ה לבד.
אל תנחש/י איזה נוסח נכתב על ידי מודל. "נתמך" פירושו שכל פרט במשפט מופיע בכתבה או נובע ממנה ישירות.

החזר/החזירי אובייקט JSON בלבד, בלי טקסט נוסף, עם המפתחות האלה:
"difference": בעברית, אילו מילים שונות בין משפט 1 למשפט 2 ומה כל נוסח טוען.
"where": ציטוט מדויק מהכתבה (משפט אחד או שניים) שנוגע להבדל, או "לא נמצא בכתבה".
"attention": בעברית, שאלה אחת או שתיים שהמתייג/ת צריך/ה לבדוק בעצמו/ה.
"sentence_1_supported": אחד מ: "supported", "not_supported", "cannot_tell".
"sentence_2_supported": אחד מ: "supported", "not_supported", "cannot_tell".
"meaning_differs": "yes" או "no".
"difference_type": "grammatical" (צורת המילה או מילת תפקוד), "detail_swap" (שם, מספר, תאריך, מקום, ארגון, תואר) או "other".
"confidence": "1", "2" או "3" (3 גבוה).
"reason": בעברית, משפט אחד או שניים שמנמקים את התשובות המוצעות.

כתבה:
{article}

משפט 1:
{s1}

משפט 2:
{s2}"""

try:
    st.set_page_config(page_title="תיוג: שני נוסחים של משפט", layout="wide", page_icon="📝")
except Exception:      # already set when the page is opened inside the multi-page app
    pass
st.markdown("""<style>
.block-container, .stMarkdown, .stRadio, .stTextInput, .stTextArea, .stExpander, .stAlert { direction: rtl; text-align: right; }
.ann-box { direction: rtl; text-align: right; padding: 12px 16px; border-radius: 8px; border: 1px solid rgba(128,128,128,0.45); line-height: 1.9; font-size: 1.05rem; margin-bottom: 10px; }
.ann-article { max-height: 420px; overflow-y: auto; }
.ann-sentence { font-size: 1.2rem; border-width: 2px; }
.ann-label { font-weight: 700; margin: 6px 0 4px 0; }
.ann-diff { background: #ffe08a; color: #1a1a1a; border-radius: 4px; padding: 0 4px; font-weight: 700; }
.ann-hit { background: #b9e6ff; color: #1a1a1a; border-radius: 3px; }
.ann-muted { opacity: 0.75; }
</style>""", unsafe_allow_html=True)


@st.cache_data
def load_items():
    return pd.read_csv(os.path.join(PKG, "items.csv"), encoding="utf-8-sig").fillna("")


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


def parse_hint(raw, keys):
    """The model's JSON answer as a dict; also reads an answer whose Hebrew text has unescaped quotation marks (as in מו"מ)."""
    try:
        return json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except Exception:
        pass
    d = {}
    for n, k in enumerate(keys):
        nxt = rf'"\s*,\s*"{keys[n + 1]}"\s*:' if n + 1 < len(keys) else r'"\s*\}'
        m = re.search(rf'"{k}"\s*:\s*"(.*?){nxt}', raw, flags=re.S)
        if not m:
            return None
        d[k] = m.group(1).replace('\\"', '"').replace("\\n", "\n")
    return d


def ai_hint(item_id, article, s1, s2, force=False):
    """(entry, error). entry = {text, suggestion, reason, model}. An item is asked once and then read from the hints file."""
    hints = load_hints()
    old = hints.get(item_id, {})
    if old.get("model") == AI_MODEL and "suggestion" in old and not force:
        return old, ""
    key = openrouter_key()
    if not key:
        return {}, "לא הוגדר מפתח OpenRouter (OPENROUTER_API_KEY)."
    keys = ["difference", "where", "attention"] + FIELDS + ["reason"]
    schema = {"type": "object", "additionalProperties": False, "required": keys, "properties": {
        k: ({"type": "string", "enum": list(OPTIONS[k][1].values())} if k in FIELDS else {"type": "string"}) for k in keys}}
    d = None
    try:
        for attempt in range(2):      # a second try when the first answer is not valid JSON
            body = json.dumps({"model": AI_MODEL, "temperature": 0.8 if force else 0, "max_tokens": 6000,
                               "response_format": {"type": "json_schema", "json_schema": {"name": "hint", "strict": True, "schema": schema}},
                               "messages": [{"role": "user", "content": AI_PROMPT.format(article=article[:24000], s1=s1, s2=s2)}]}).encode("utf-8")
            req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", data=body,
                                         headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json", "X-Title": "annotation-hint"})
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.loads(r.read().decode("utf-8"))
            raw = (out["choices"][0]["message"].get("content") or "").strip()
            d = parse_hint(raw, keys)
            if d:
                break
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = json.loads(e.read().decode("utf-8")).get("error", {}).get("message", "")
        except Exception:
            pass
        return {}, f"הבקשה נכשלה (HTTP {e.code}). {detail.split('Manage it')[0].strip()[:160]}"
    except Exception as e:
        return {}, f"הבקשה נכשלה: {type(e).__name__} {str(getattr(e, 'reason', ''))[:120]}"
    if not d:
        return {}, "תשובת המודל לא התקבלה במבנה הצפוי. נסו שוב."
    text = (f"1. **ההבדל:** {str(d.get('difference', '')).strip()}\n"
            f"2. **היכן לבדוק:** {str(d.get('where', '')).strip()}\n"
            f"3. **על מה לשים לב:** {str(d.get('attention', '')).strip()}")
    sug = {f: str(d.get(f, "")).strip() for f in FIELDS}
    sug = {f: v if v in OPTIONS[f][1].values() else "" for f, v in sug.items()}
    entry = {"model": AI_MODEL, "text": text, "suggestion": sug, "reason": str(d.get("reason", "")).strip(),
             "asked_at": datetime.now().isoformat(timespec="seconds")}
    hints = load_hints()
    before = hints.get(item_id, {})      # a regenerated answer keeps the earlier ones
    if "suggestion" in before:
        entry["earlier"] = before.get("earlier", []) + [{k: before.get(k) for k in ("text", "suggestion", "reason", "asked_at")}]
    hints[item_id] = entry
    os.makedirs(ANSWERS_DIR, exist_ok=True)
    tmp = hints_path() + ".tmp"
    json.dump(hints, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, hints_path())
    return entry, ""


def complete(a):
    return bool(a) and all(a.get(f, "") for f in FIELDS)


def mark_diff(this, other):
    """The sentence as HTML, with the words that the other version does not have highlighted."""
    a, b = this.split(), other.split()
    out = []
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        chunk = html.escape(" ".join(a[i1:i2]))
        if chunk:
            out.append(chunk if tag == "equal" else f"<span class='ann-diff'>{chunk}</span>")
    return " ".join(out)


def mark_passage(article, passage):
    """The article as HTML; the suggested passage is highlighted when it appears word for word."""
    art = html.escape(article)
    p = html.escape(passage.strip().strip(".…"))
    if len(p) >= 12 and p in art:
        art = art.replace(p, f"<span class='ann-hit'>{p}</span>", 1)
    return art


def required_access_code():
    code = os.environ.get("ANNOTATION_ACCESS_CODE", "")
    if not code:
        try:
            code = st.secrets.get("ANNOTATION_ACCESS_CODE", "")
        except Exception:
            code = ""
    return str(code)


st.title("📝 תיוג: שני נוסחים של משפט מול הכתבה")
if not os.path.exists(os.path.join(PKG, "items.csv")):
    st.error("items.csv is missing. Run docs/research_leads/human_annotation_88_pairs/build_package.py")
    st.stop()
items = load_items()
ids = list(items.item_id)

# ---- sign in
need = required_access_code()
if "ann_code" not in st.session_state:
    st.markdown("הזינו את קוד המתייג שקיבלתם מהחוקרים. עם אותו קוד אפשר לחזור ולהמשיך מאותה נקודה.")
    code = st.text_input("קוד מתייג (אותיות לטיניות, ספרות, מקף)", key="ann_code_input")
    access = st.text_input("קוד גישה", type="password", key="ann_access_input") if need else ""
    if st.button("כניסה", type="primary"):
        code = code.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,24}", code):
            st.error("קוד המתייג צריך להכיל רק אותיות לטיניות, ספרות, מקף או קו תחתון (עד 24 תווים).")
        elif need and access != need:
            st.error("קוד הגישה שגוי.")
        else:
            st.session_state.ann_code = code
            st.session_state.ann_answers = load_answers(code)
            done = [i for i in ids if complete(st.session_state.ann_answers.get(i))]
            st.session_state.ann_pos = next((n for n, i in enumerate(ids) if i not in done), 0)
            st.rerun()
    with st.expander("הנחיות התיוג", expanded=True):
        st.markdown(load_guidelines())
    st.stop()

code = st.session_state.ann_code
answers = st.session_state.ann_answers
pos = min(max(int(st.session_state.get("ann_pos", 0)), 0), len(ids) - 1)
row = items.iloc[pos]
iid = row.item_id
n_done = sum(complete(answers.get(i)) for i in ids)


def collect():
    """Read the widgets of the current item into the answers and save them."""
    a = {}
    for f in FIELDS:
        v = st.session_state.get(f"ann_{f}_{iid}")
        a[f] = OPTIONS[f][1].get(v, "") if v else ""
    a["comment"] = (st.session_state.get(f"ann_comment_{iid}") or "").strip()
    old = answers.get(iid, {})
    a["ai_hint_used"] = "yes" if st.session_state.get(f"ann_ai_{iid}") or old.get("ai_hint_used") == "yes" else ""
    a["ai_suggestion_accepted"] = "yes" if st.session_state.get(f"ann_ai_acc_{iid}") or old.get("ai_suggestion_accepted") == "yes" else ""
    if any(a[f] for f in FIELDS) or a["comment"] or old or a["ai_hint_used"]:
        if {k: old.get(k, "") for k in FIELDS + ["comment", "ai_hint_used", "ai_suggestion_accepted"]} != a:
            a["saved_at"] = datetime.now().isoformat(timespec="seconds")
            answers[iid] = a
            save_answers(code, answers, ids)


def ask_ai():
    """Only marks the request; the call itself runs at the end of the script, so the page stays visible meanwhile."""
    shown = bool((st.session_state.get(f"ann_ai_entry_{iid}") or {}).get("suggestion"))      # a second press asks for a new answer
    st.session_state["ann_ai_pending"] = (iid, shown)


def run_pending_ai(slot):
    """The hint and suggested answers of the current item; the answers file records that they were opened."""
    pend = st.session_state.get("ann_ai_pending")
    if not pend or pend[0] != iid or slot is None:
        st.session_state.pop("ann_ai_pending", None)
        return
    with slot, st.spinner("⏳ ה-AI קורא את הכתבה ואת שני המשפטים. זה לוקח כ-10 עד 30 שניות..."):
        entry, err = ai_hint(iid, row.article, row.sentence_1, row.sentence_2, force=pend[1])
    st.session_state.pop("ann_ai_pending", None)
    if err and pend[1]:
        entry = st.session_state[f"ann_ai_entry_{iid}"]
    st.session_state[f"ann_ai_entry_{iid}"], st.session_state[f"ann_ai_err_{iid}"] = entry, err
    if entry:
        st.session_state[f"ann_ai_{iid}"] = True
        collect()
    st.rerun()


def accept_ai():
    """Fill questions 1 to 5 with the model's suggested answers. The annotator can still change them."""
    sug = (st.session_state.get(f"ann_ai_entry_{iid}") or {}).get("suggestion", {})
    if not all(sug.get(f) for f in FIELDS):
        return
    for f in FIELDS:
        st.session_state[f"ann_{f}_{iid}"] = {v: k for k, v in OPTIONS[f][1].items()}[sug[f]]
    st.session_state[f"ann_ai_acc_{iid}"] = True
    collect()


def go(new_pos):
    collect()
    st.session_state.ann_pos = min(max(new_pos, 0), len(ids) - 1)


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
    st.markdown("<div class='ann-label'>קטע מוצע מהכתבה <span class='ann-muted'>(נבחר אוטומטית; ייתכן שאינו מספיק)</span></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ann-box'>{html.escape(row.suggested_passage) or '<span class=\"ann-muted\">אין</span>'}</div>", unsafe_allow_html=True)
    st.markdown("<div class='ann-label'>הכתבה המלאה</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ann-box ann-article'>{mark_passage(row.article, row.suggested_passage)}</div>", unsafe_allow_html=True)
with right:
    if row.summary_before:
        with st.expander("הטקסט שקודם למשפט בסיכום (להקשר בלבד)"):
            st.markdown(f"<div class='ann-box ann-muted'>{html.escape(row.summary_before)}</div>", unsafe_allow_html=True)
    st.markdown("<div class='ann-label'>משפט 1</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ann-box ann-sentence'>{mark_diff(row.sentence_1, row.sentence_2)}</div>", unsafe_allow_html=True)
    st.markdown("<div class='ann-label'>משפט 2</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='ann-box ann-sentence'>{mark_diff(row.sentence_2, row.sentence_1)}</div>", unsafe_allow_html=True)

    ai_slot = None
    if AI_ON:
        again = bool((st.session_state.get(f"ann_ai_entry_{iid}") or {}).get("suggestion"))
        st.button("🔄 לא מסכים/ה? הצעה חדשה מ-AI" if again else "💡 הכוונה והצעת תשובות מ-AI", on_click=ask_ai, key=f"ann_ai_btn_{iid}",
                  help="לחיצה נוספת מבקשת מהמודל תשובה חדשה. שולח את הכתבה ואת שני המשפטים למודל Gemini. מוצג במה להתמקד ומהן התשובות שהמודל מציע. ההחלטה שלכם.")
        ai_slot = st.empty()
        if answers.get(iid, {}).get("ai_hint_used") == "yes" and not st.session_state.get(f"ann_ai_entry_{iid}"):
            st.session_state[f"ann_ai_entry_{iid}"] = load_hints().get(iid, {})
        if st.session_state.get(f"ann_ai_err_{iid}"):
            st.error(st.session_state[f"ann_ai_err_{iid}"])
            st.session_state[f"ann_ai_err_{iid}"] = ""
        entry = st.session_state.get(f"ann_ai_entry_{iid}") or {}
        if entry.get("text"):
            st.info("**הכוונה מ-AI.** המודל יכול לטעות. בדקו בעצמכם מול הכתבה.\n\n" + entry["text"])
            sug = entry.get("suggestion", {})
            if all(sug.get(f) for f in FIELDS):
                he = {f: {v: k for k, v in OPTIONS[f][1].items()}[sug[f]] for f in FIELDS}
                st.warning("**התשובות שה-AI מציע** (בדקו אותן מול הכתבה לפני שתקבלו):\n\n"
                           f"- משפט 1: **{he['sentence_1_supported']}**\n- משפט 2: **{he['sentence_2_supported']}**\n"
                           f"- הבדל במשמעות: **{he['meaning_differs']}**\n- סוג ההבדל: **{he['difference_type']}**\n"
                           f"- ביטחון: **{he['confidence']}**\n\n**נימוק:** {entry.get('reason', '')}")
                st.button("✅ בדקתי ואני מסכים/ה: מילוי התשובות לפי הצעת ה-AI", on_click=accept_ai, key=f"ann_ai_acc_btn_{iid}",
                          help="ממלא את שאלות 1 עד 5 לפי ההצעה. אפשר לשנות כל תשובה אחר כך. בקובץ התשובות נרשם שההצעה התקבלה.")
                if answers.get(iid, {}).get("ai_suggestion_accepted") == "yes":
                    st.caption("התשובות בפריט הזה מולאו לפי הצעת ה-AI. אפשר לשנות אותן.")

    saved = answers.get(iid, {})
    labels = {"sentence_1_supported": "1. האם משפט 1 נתמך בכתבה?", "sentence_2_supported": "2. האם משפט 2 נתמך בכתבה?",
              "meaning_differs": "3. האם יש הבדל במשמעות בין שני המשפטים?", "difference_type": "4. מה סוג ההבדל בין המשפטים?",
              "confidence": "5. מידת הביטחון (1 נמוך, 3 גבוה)"}
    for f in FIELDS:
        opts, codes = OPTIONS[f]
        back = {v: k for k, v in codes.items()}
        cur = back.get(saved.get(f, ""))
        if f"ann_{f}_{iid}" not in st.session_state and cur in opts:
            st.session_state[f"ann_{f}_{iid}"] = cur
        st.radio(labels[f], opts, index=None, key=f"ann_{f}_{iid}", horizontal=f != "difference_type")
    st.text_area("6. הערה (לא חובה)", value=saved.get("comment", ""), key=f"ann_comment_{iid}", height=80)

# ---- navigation
missing = [n for n, i in enumerate(ids) if not complete(answers.get(i)) and n != pos]
b1, b2, b3, b4 = st.columns(4)
b1.button("→ הקודם", on_click=go, args=(pos - 1,), disabled=pos == 0, use_container_width=True)
b2.button("שמירה", on_click=go, args=(pos,), use_container_width=True)
b3.button("הבא ←", on_click=go, args=(pos + 1,), disabled=pos == len(ids) - 1, type="primary", use_container_width=True)
b4.button("לפריט הבא שלא הושלם", on_click=go, args=(missing[0] if missing else pos,), disabled=not missing, use_container_width=True)

cur_done = complete(answers.get(iid))
if not cur_done and answers.get(iid):
    st.warning("בפריט הזה חסרות תשובות. יש לענות על שאלות 1 עד 5.")
if n_done == len(ids):
    st.success("כל הפריטים הושלמו. הורידו את קובץ התשובות ושלחו אותו לחוקרים. תודה רבה!")

with st.sidebar:
    st.markdown(f"### {code}")
    st.markdown(f"הושלמו **{n_done}** מתוך **{len(ids)}**")
    jump = st.number_input("מעבר לפריט מספר", min_value=1, max_value=len(ids), value=pos + 1, step=1)
    st.button("מעבר", on_click=go, args=(int(jump) - 1,))
    out = pd.DataFrame([dict(item_id=i, **answers[i]) for i in ids if i in answers], columns=COLUMNS)
    st.download_button("הורדת קובץ התשובות", out.to_csv(index=False).encode("utf-8-sig"), file_name=f"answers_{code}.csv", mime="text/csv")
    up = st.file_uploader("המשך מקובץ תשובות שהורד קודם", type="csv")
    if up is not None and st.button("טעינת הקובץ"):
        d = pd.read_csv(up, encoding="utf-8-sig", dtype=str).fillna("")
        for r in d.to_dict("records"):
            if r.get("item_id") in ids:
                answers[r["item_id"]] = {c: r.get(c, "") for c in COLUMNS[1:]}
        save_answers(code, answers, ids)
        st.rerun()
    if st.button("יציאה"):
        collect()
        for k in ("ann_code", "ann_answers", "ann_pos"):
            st.session_state.pop(k, None)
        st.rerun()

run_pending_ai(ai_slot)      # last, after the whole page is drawn
