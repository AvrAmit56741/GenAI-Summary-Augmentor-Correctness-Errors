"""Grammatical edited evidence for training. The edited passage E' is made by replacing words, which can break agreement
(gender, number, definiteness) around the replaced word. Here an open LLM repairs only such grammar errors in E'.
Usage (in the data folder): make_fluent_evidence.py <hub id of the LLM>
Writes evq_train_fluent.csv: evq_train.csv with E_cf replaced where the repair passed the checks (column cf_fluent = 1),
and fluent_sample_to_read.csv, 40 repairs for a Hebrew reader. A repair is kept only if every injected word is still in the
passage, no faithful word came back, no letter of another script was added, at most six words were added or removed, and the
length changed by less than 20%; otherwise the original E' stays."""
import sys, re, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HUB = sys.argv[1]; dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(HUB); lm = AutoModelForCausalLM.from_pretrained(HUB, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
PROMPT = "בקטע הבא הוחלפו מילים, וייתכן שנוצרו סביבן שגיאות דקדוק (התאמה במין, במספר או ביידוע). תקנו רק שגיאות דקדוק כאלה. אל תשנו אף עובדה, שם או מספר, ואל תחליפו את המילים האלה: {w}. אם אין שגיאה, החזירו את הקטע בדיוק כפי שהוא. החזירו רק את הקטע.\n\nקטע:\n{e}"
words = lambda t: re.findall(r"\w+", str(t))
foreign = lambda t: set(re.findall(r"[^\W\d_\u0590-\u05FF]", t))      # letters that are not Hebrew: a repair may not bring in new ones
def changed(a, b): import difflib; return sum(1 for x in difflib.ndiff(a.split(), b.split()) if x[0] in "+-")      # a grammar repair touches few words
def repair(e, keep):
    msg = [{"role": "user", "content": PROMPT.format(w=", ".join(keep), e=e)}]
    try: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.no_grad(): o = lm.generate(**ids, max_new_tokens=500, do_sample=False)
    return re.sub(r"<think>.*?</think>", "", tok.decode(o[0, ids.input_ids.shape[1]:], skip_special_tokens=True), flags=re.S).strip()
tr = pd.read_csv("evq_train.csv"); N = int(sys.argv[2]) if len(sys.argv) > 2 else None      # optional: only the first N distinct passages (a test)
cache, new, flag = {}, [], []
for r in tr.itertuples():
    if not isinstance(r.E_cf, str): new.append(r.E_cf); flag.append(0); continue
    inj = [x for x in words(r.s_minus) if x not in words(r.s_plus)]; fai = [x for x in words(r.s_plus) if x not in words(r.s_minus) and x not in r.E_cf]
    key = (r.E_cf, tuple(inj))
    if key not in cache:
        if N is not None and len(cache) >= N: cache[key] = (r.E_cf, 0)
        else:
            out = repair(r.E_cf, inj); ok = bool(inj) and all(x in out for x in inj) and not any(x in out for x in fai) and 0.8 < len(out) / len(r.E_cf) < 1.2 and foreign(out) <= foreign(r.E_cf) and changed(r.E_cf, out) <= 6
            cache[key] = (out, int(out != r.E_cf)) if ok else (r.E_cf, 0)
    new.append(cache[key][0]); flag.append(cache[key][1])
out = tr.assign(E_cf_original=tr.E_cf, E_cf=new, cf_fluent=flag); out.to_csv("evq_train_fluent.csv", index=False)
ch = out[out.cf_fluent == 1].drop_duplicates("E_cf"); ch.sample(min(40, len(ch)), random_state=0)[["s_plus", "s_minus", "E_cf_original", "E_cf"]].to_csv("fluent_sample_to_read.csv", index=False)
print("four-row rows", int(tr.E_cf.notna().sum()), "| distinct edited passages", len(cache), "| repaired (changed and passed the checks)", sum(v[1] for v in cache.values()))
