"""Two tests that need an open LLM on the GPU (default Qwen3 8B). Usage (in the data folder): make_qwen_rewrites.py [hub id]
1. xreal_symmetric.csv: BOTH versions of every real pair are rewritten by the same LLM with the same prompt, so the erroneous and the
   corrected sentence carry the same writing style. A verifier that only detects LLM-written corrections loses its signal here.
   Column difference_kept: the words that tell the two versions apart survive in both rewritings (the error is still there).
2. xtest_real_edited_reworded.csv: the edited-evidence test on real errors with both passages rewritten in other words, so the
   decisive words are no longer a verbatim copy. Column kind: verbatim | reworded, by whether the decisive words survived.
Both write a sample for a Hebrew reader (rewrites_sample_to_read.csv): an LLM may change a fact while rewording."""
import sys, re, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HUB = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-8B"; dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(HUB); lm = AutoModelForCausalLM.from_pretrained(HUB, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
P_SENT = "נסחו מחדש את המשפט הבא בסגנון עיתונאי אחיד. שמרו על כל העובדות בדיוק כפי שהן כתובות, גם אם הן נראות שגויות: שמות, מספרים, זמן, מין, מי עשה מה למי, שלילה וכיוון. אל תתקנו, אל תוסיפו ואל תשמיטו מידע. החזירו רק את המשפט המנוסח מחדש.\n\nמשפט:\n{t}"
P_EV = "נסחו מחדש את הקטע הבא במילים אחרות ובמבנה משפטים אחר. שמרו על כל העובדות בדיוק: שמות, מספרים, תאריכים, מי עשה מה למי, שלילה וכיוון. אל תוסיפו ואל תשמיטו מידע. החזירו רק את הקטע המנוסח מחדש.\n\nקטע:\n{t}"
cache = {}
def gen(prompt, t, n=400):
    k = (prompt, str(t))
    if k in cache: return cache[k]
    msg = [{"role": "user", "content": prompt.format(t=str(t))}]
    try: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.no_grad(): o = lm.generate(**ids, max_new_tokens=n, do_sample=False)
    cache[k] = re.sub(r"<think>.*?</think>", "", tok.decode(o[0, ids.input_ids.shape[1]:], skip_special_tokens=True), flags=re.S).strip(); return cache[k]
words = lambda t: re.findall(r"\w+", str(t)); only = lambda a, b: [x for x in words(a) if x not in words(b)]
old = pd.read_csv("evq_real_pairs.csv").assign(group="first"); new = pd.read_csv("real_new_test.csv").rename(columns={"finding_id": "fid"}).assign(group="new")
d = pd.concat([old[["fid", "group", "E", "E_minus", "s_plus", "s_minus"]], new[["fid", "group", "E", "E_minus", "s_plus", "s_minus"]]], ignore_index=True).rename(columns={"s_plus": "s_plus_orig", "s_minus": "s_minus_orig"})
import os; LIMIT = int(os.environ.get("LIMIT", 0))      # LIMIT=n: a smoke run on the first n pairs
if LIMIT: d = d.groupby("group").head(LIMIT).reset_index(drop=True)
d["s_plus"] = [gen(P_SENT, t, 200) for t in d.s_plus_orig]; d["s_minus"] = [gen(P_SENT, t, 200) for t in d.s_minus_orig]
d["difference_kept"] = [bool(only(p, m) or only(m, p)) and all(w in rp for w in only(p, m)) and all(w in rm for w in only(m, p)) and rp != rm for p, m, rp, rm in zip(d.s_plus_orig, d.s_minus_orig, d.s_plus, d.s_minus)]
d.to_csv("xreal_symmetric.csv", index=False); d[d.difference_kept].to_csv("xreal_symmetric_kept.csv", index=False)
print("symmetric rewriting: pairs", len(d), "| difference kept in both rewritings", int(d.difference_kept.sum()), "| identical rewritings", int((d.s_plus == d.s_minus).sum()))
q = pd.read_csv("real_four_row_test.csv").rename(columns={"E": "E_orig", "E_cf": "E_cf_orig"}); q = q.head(LIMIT) if LIMIT else q; q["E"] = [gen(P_EV, t) for t in q.E_orig]; q["E_cf"] = [gen(P_EV, t) for t in q.E_cf_orig]
q["kind"] = ["verbatim" if all(w in e for w in only(p, m)) and all(w in ec for w in only(m, p)) else "reworded" for p, m, e, ec in zip(q.s_plus, q.s_minus, q.E, q.E_cf)]
q.insert(0, "id", range(len(q))); q.to_csv("xtest_real_edited_reworded.csv", index=False)
print("edited evidence, reworded: items", len(q), "| decisive words", q.kind.value_counts().to_dict())
# 3. a larger edited-evidence test: for the real pairs whose corrected words are NOT verbatim in the evidence, the LLM edits the shared evidence so that it states the erroneous sentence
P_EDIT = "לפניכם קטע מכתבה ומשפט. שנו בקטע כמה שפחות מילים כך שהקטע יתמוך במשפט במלואו ולא יסתור אותו. אל תעתיקו את המשפט לתוך הקטע, אל תוסיפו משפטים ואל תשנו שום פרט אחר. החזירו רק את הקטע המתוקן.\n\nמשפט:\n{s}\n\nקטע:\n{t}"
if os.path.exists("xreal_forced.csv"):
    f = pd.read_csv("xreal_forced.csv"); done_ = set(pd.read_csv("xtest_real_edited_forced.csv").fid) if os.path.exists("xtest_real_edited_forced.csv") else set(); f = f[~f.fid.isin(done_)].reset_index(drop=True); f = f.head(LIMIT) if LIMIT else f
    f["E_cf"] = [gen(P_EDIT.replace("{s}", str(sm)), e) for sm, e in zip(f.s_minus, f.E)]
    f["kind"] = ["llm_edit_checked" if ec != e and .7 < len(ec) / max(1, len(e)) < 1.3 and all(w in ec for w in only(sm, sp)) and str(sm).strip() not in ec else "llm_edit_unchecked" for e, ec, sp, sm in zip(f.E, f.E_cf, f.s_plus, f.s_minus)]
    f.insert(0, "id", range(len(f))); f[["id", "fid", "doc_id", "group", "kind", "E", "E_cf", "s_plus", "s_minus"]].to_csv("xtest_real_edited_llm.csv", index=False)
    print("edited evidence written by the LLM: items", len(f), "|", f.kind.value_counts().to_dict(), "(checked: the passage changed, kept its length, holds the erroneous words and does not copy the sentence)")
    f.sample(min(40, len(f)), random_state=0)[["s_plus", "s_minus", "E", "E_cf", "kind"]].to_csv("edited_evidence_sample_to_read.csv", index=False)
pd.concat([d.sample(min(30, len(d)), random_state=0)[["s_plus_orig", "s_plus", "s_minus_orig", "s_minus", "difference_kept"]], q[["E_orig", "E", "E_cf_orig", "E_cf", "s_plus", "s_minus", "kind"]]]).to_csv("rewrites_sample_to_read.csv", index=False)
