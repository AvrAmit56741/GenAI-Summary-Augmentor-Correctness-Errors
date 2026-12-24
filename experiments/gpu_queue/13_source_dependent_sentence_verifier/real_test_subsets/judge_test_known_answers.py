import json, os, sys, time, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
ROOT=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../../../..")); sys.path.insert(0, ROOT+"/paper/results/eval")
import exp_family_gap as g
d=pd.read_csv(os.environ.get("EVQ_VALIDATION","evq_validation.csv")); d=d[d.k=="k1"]
d=pd.concat([x.sample(min(len(x),4),random_state=0) for _,x in d.groupby("family")]).sample(frac=1,random_state=0).head(45)
items=[dict(i=f"e{r.pid}",E=r.E,s=r.s_minus,err=1,fam=r.family) for r in d.itertuples()]+[dict(i=f"f{r.pid}",E=r.E,s=r.s_plus,err=0,fam="") for r in d.itertuples()]
SYSTEM=("You check one sentence of a Hebrew summary against a passage from the Hebrew source article.\n"
 "1. real_error: \"yes\" if the sentence states something the passage contradicts or does not support; \"no\" if every detail is supported; \"unclear\" if the passage is not enough to decide.\n"
 "2. family: if real_error is yes, the one family that names the MECHANISM of the error (what changed in the words); otherwise \"none\".\n"
 "Answer with JSON only: {\"real_error\": \"yes|no|unclear\", \"family\": \"<family name|other|none>\"}.\n\nFamilies:\n"+"\n".join(f"- {k}: {v}" for k,v in g.FAMILIES.items()))
key=g.fs.get_key()
def one(a):
    m,it=a
    for t in range(4):
        try:
            r=requests.post("https://openrouter.ai/api/v1/chat/completions",headers={"Authorization":f"Bearer {key}"},timeout=180,
              json={"model":m,"temperature":0,"max_tokens":1500,"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":f"Passage:\n{it['E']}\n\nSentence:\n{it['s']}"}]})
            r.raise_for_status(); j=r.json(); x=j["choices"][0]["message"]["content"] or ""; o=json.loads(x[x.find("{"):x.rfind("}")+1])
            return dict(model=m,i=it["i"],err=it["err"],fam=it["fam"],p_err=str(o.get("real_error","")),p_fam=str(o.get("family","")),cost=j.get("usage",{}).get("cost",0))
        except Exception as e: time.sleep(2**t)
    return dict(model=m,i=it["i"],err=it["err"],fam=it["fam"],p_err="FAIL",p_fam="",cost=0)
M=["openai/gpt-5.4-mini","google/gemini-4-hydrogen","anthropic/claude-haiku-4.5","google/gemini-4-carbon"]
with ThreadPoolExecutor(8) as ex: R=pd.DataFrame(list(ex.map(one,[(m,it) for m in M for it in items])))
R.to_csv("judge_test_known_answers_results.csv",index=False)
for m,x in R.groupby("model",sort=False):
    e=x[x.err==1]; f=x[x.err==0]
    print(f"{m:28s} errors caught {100*(e.p_err=='yes').mean():3.0f}% | faithful accepted {100*(f.p_err=='no').mean():3.0f}% (unclear {100*(f.p_err=='unclear').mean():.0f}%) | right family, of caught {100*(e[e.p_err=='yes'].p_fam==e[e.p_err=='yes'].fam).mean():3.0f}% | fails {(x.p_err=='FAIL').sum()} | cost ${x.cost.sum():.2f} for {len(x)}")
