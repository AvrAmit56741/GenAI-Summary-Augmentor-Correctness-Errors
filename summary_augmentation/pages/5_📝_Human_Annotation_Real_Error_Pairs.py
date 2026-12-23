"""Annotation page: two versions of one summary sentence against the article (88 real LLM errors, blind).

Reads   docs/research_leads/human_annotation_88_pairs/items.csv and guidelines_he.md   (never the key file)
Writes  <answers dir>/answers_<annotator code>.csv after every change
        answers dir = $ANNOTATION_ANSWERS_DIR, default docs/research_leads/human_annotation_88_pairs/answers
Access  if $ANNOTATION_ACCESS_CODE (or st.secrets["ANNOTATION_ACCESS_CODE"]) is set, the page asks for it first
Run alone, without the other pages of the app:
        streamlit run "summary_augmentation/pages/5_📝_Human_Annotation_Real_Error_Pairs.py"
"""
import difflib
import html
import os
import re
from datetime import datetime

import pandas as pd
import streamlit as st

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
COLUMNS = ["item_id"] + FIELDS + ["comment", "saved_at"]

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
    if any(a[f] for f in FIELDS) or a["comment"] or old:
        if {k: old.get(k, "") for k in FIELDS + ["comment"]} != a:
            a["saved_at"] = datetime.now().isoformat(timespec="seconds")
            answers[iid] = a
            save_answers(code, answers, ids)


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

    saved = answers.get(iid, {})
    labels = {"sentence_1_supported": "1. האם משפט 1 נתמך בכתבה?", "sentence_2_supported": "2. האם משפט 2 נתמך בכתבה?",
              "meaning_differs": "3. האם יש הבדל במשמעות בין שני המשפטים?", "difference_type": "4. מה סוג ההבדל בין המשפטים?",
              "confidence": "5. מידת הביטחון (1 נמוך, 3 גבוה)"}
    for f in FIELDS:
        opts, codes = OPTIONS[f]
        back = {v: k for k, v in codes.items()}
        cur = back.get(saved.get(f, ""))
        st.radio(labels[f], opts, index=opts.index(cur) if cur in opts else None, key=f"ann_{f}_{iid}", horizontal=f != "difference_type")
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
