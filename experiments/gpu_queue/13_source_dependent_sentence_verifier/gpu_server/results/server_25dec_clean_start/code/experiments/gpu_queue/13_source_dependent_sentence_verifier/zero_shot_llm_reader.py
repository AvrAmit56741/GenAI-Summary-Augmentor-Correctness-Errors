"""Zero-shot LLM as the reader of (evidence, sentence): P(yes)/(P(yes)+P(no)) for 'is the sentence fully supported by the passage'."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import sys, json, numpy as np, pandas as pd, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
base = sys.argv[1]; dev = "mps"
PROMPT = "לפניכם קטע מכתבה ואחריו משפט. האם כל פרט במשפט (שמות, מספרים, מי עשה מה, זמן, כיוון) נתמך בקטע? ענו במילה אחת: כן או לא.\n\nקטע:\n{e}\n\nמשפט:\n{s}"
tok = AutoTokenizer.from_pretrained(base); lm = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16).to(dev).eval()
yes = tok("כן", add_special_tokens=False).input_ids[0]; no = tok("לא", add_special_tokens=False).input_ids[0]; assert yes != no
def score(E, S):
    out = []
    for e, s in zip(E, S):
        msg = [{"role": "user", "content": PROMPT.format(e=e, s=s)}]
        try: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: text = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.no_grad(): lg = lm(**ids).logits[0, -1].float()
        out.append(float(torch.softmax(lg[[no, yes]], -1)[1]))
    return np.array(out)
auc = lambda pos, neg: float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
def rep(name, c, e):
    t = float(np.median(np.r_[c, e]))
    print(f"{name}: n {len(c)} AUC {auc(c, e):.3f} | flagged at 0.5: erroneous {np.mean(e < .5):.3f} corrected {np.mean(c < .5):.3f} | at the median score: erroneous {np.mean(e < t):.3f} corrected {np.mean(c < t):.3f} | erroneous lower by >0.05: {np.mean(c - e > .05):.3f}, higher: {np.mean(e - c > .05):.3f}", flush=True)
r = pd.read_csv("evq_real_pairs.csv"); c, e = score(r.E, r.s_plus), score(r.E_minus, r.s_minus); rep("REAL 92 " + base, c, e)
pd.DataFrame(dict(fid=r.fid, family=r.family, cor=c, err=e)).to_csv("llm_zs_" + base.split("/")[-1] + ".csv", index=False)
v = pd.read_csv("evq_validation.csv"); q = v[v.E_cf.notna()].head(100)
a, b, c2, d = score(q.E, q.s_plus), score(q.E, q.s_minus), score(q.E_cf, q.s_minus), score(q.E_cf, q.s_plus)
rep("INJECTED 100, real evidence", a, b); print("same sentence, two sources AUC", round(auc(np.r_[a, c2], np.r_[d, b]), 3))
