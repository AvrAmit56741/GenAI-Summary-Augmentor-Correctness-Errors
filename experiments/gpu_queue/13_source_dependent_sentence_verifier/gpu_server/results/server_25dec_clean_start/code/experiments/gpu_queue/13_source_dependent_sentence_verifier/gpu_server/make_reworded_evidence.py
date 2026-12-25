"""Rewrite the evidence in other words with an open LLM, to test whether the verifier needs the exact words of the article.
Usage (in the data folder): make_reworded_evidence.py <hub id of the LLM>
Writes evq_validation_reworded.csv (distinct four-row items) and evq_real_pairs_reworded.csv, and reworded_sample_to_read.csv:
40 rewritings that a Hebrew reader must check before the result is used (an LLM may change a fact while rewording)."""
import sys, re, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HUB = sys.argv[1]; dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(HUB); lm = AutoModelForCausalLM.from_pretrained(HUB, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
PROMPT = "נסחו מחדש את הקטע הבא במילים אחרות ובמבנה משפטים אחר. שמרו על כל העובדות בדיוק: שמות, מספרים, תאריכים, מי עשה מה למי, שלילה וכיוון. אל תוסיפו ואל תשמיטו מידע. החזירו רק את הקטע המנוסח מחדש.\n\nקטע:\n{e}"
cache = {}
def reword(e):
    e = str(e)
    if e in cache: return cache[e]
    msg = [{"role": "user", "content": PROMPT.format(e=e)}]
    try: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
    with torch.no_grad(): o = lm.generate(**ids, max_new_tokens=400, do_sample=False)
    cache[e] = re.sub(r"<think>.*?</think>", "", tok.decode(o[0, ids.input_ids.shape[1]:], skip_special_tokens=True), flags=re.S).strip(); return cache[e]
words = lambda t: re.findall(r"\w+", str(t))
def kept(sent_a, sent_b, ev): w = [x for x in words(sent_a) if x not in words(sent_b)]; return bool(w) and all(x in ev for x in w)      # the words that tell the two sentences apart are still verbatim in the evidence
va = pd.read_csv("evq_validation.csv"); vq = va[va.E_cf.notna()].drop_duplicates(["doc_id", "s_plus", "s_minus"]).copy()
vq["E_rw"] = [reword(e) for e in vq.E]; vq["E_cf_rw"] = [reword(e) for e in vq.E_cf]
vq["key_words_verbatim"] = [kept(r.s_plus, r.s_minus, r.E_rw) and kept(r.s_minus, r.s_plus, r.E_cf_rw) for r in vq.itertuples()]; vq.to_csv("evq_validation_reworded.csv", index=False)
real = pd.read_csv("evq_real_pairs.csv"); real["E_rw"] = [reword(e) for e in real.E]; real["E_minus_rw"] = [reword(e) for e in real.E_minus]
real["key_words_verbatim"] = [kept(r.s_plus, r.s_minus, r.E_rw) for r in real.itertuples()]; real.to_csv("evq_real_pairs_reworded.csv", index=False)
vq.sample(min(40, len(vq)), random_state=0)[["s_plus", "s_minus", "E", "E_rw", "E_cf", "E_cf_rw"]].to_csv("reworded_sample_to_read.csv", index=False)
print("four-row items", len(vq), "key words still verbatim", int(vq.key_words_verbatim.sum()), "| real pairs", len(real), "verbatim", int(real.key_words_verbatim.sum()))
