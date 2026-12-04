import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import roc_auc_score
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
R="/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors"
OUT=os.path.dirname(os.path.abspath(__file__))
BLUE,ORANGE,AQUA,GRAY,INK,INK2="#2a78d6","#eb6834","#1baf7a","#a3a29c","#1d1c1a","#52514e"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":INK2,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e5e0","grid.linewidth":.6,"axes.axisbelow":True,"legend.frameon":False,
 "figure.facecolor":"white","savefig.facecolor":"white"})
s=pd.read_csv(f"{R}/paper/results/eval/scores.csv")
r=pd.read_csv(f"{R}/docs/research_leads/jev_judge_pilot/jev_full_raw_data.csv"); s["plen"]=r.premise_len_chars.values
def save(f,n): f.savefig(f"{OUT}/{n}.png",dpi=200,bbox_inches="tight",pad_inches=.15); plt.close(f); print(n)

# AUC bars
names={"MorphEvalHeb":"Fine-tuned NeoDictaBERT (MorphEvalHeb)","Jev":"Jev decision model, zero-shot","ENFS":"ENFS (entity overlap)","SummaC-ZS":"SummaC-ZS (NLI)",
 "FactCG":"FactCG (English checker)","ROUGE-2":"ROUGE-2","BERTScore (AlephBERT)":"BERTScore (AlephBERT)","BERTScore (heBERT)":"BERTScore (heBERT)","Token F1":"Token F1","BLEU":"BLEU","ROUGE-L":"ROUGE-L","chrF":"chrF"}
a={k:roc_auc_score(s.y,s[k]) for k in names}; ks=sorted(a,key=a.get)
f,ax=plt.subplots(figsize=(7,4.2))
c=[BLUE if k=="MorphEvalHeb" else ORANGE if k=="Jev" else GRAY for k in ks]
ax.barh(range(len(ks)),[a[k] for k in ks],color=c,height=.62)
for i,k in enumerate(ks): ax.text(a[k]+.008,i,f"{a[k]:.3f}",va="center",fontsize=9,color=INK)
ax.set_yticks(range(len(ks)),[names[k] for k in ks]); ax.axvline(.5,color=INK2,ls=":",lw=.9); ax.text(.505,-.9,"chance",fontsize=8,color=INK2)
ax.set(xlim=(.3,1.05),xlabel="ROC AUC, 4,024 Hebrew article/summary pairs"); ax.grid(axis="y",visible=False)
save(f,"fig_auc")

# reliability
grp=np.where(s.doc_id.notna(),s.doc_id.astype(str),"u"+s.uid.astype(str)); pr=np.zeros(len(s))
for tr,te in GroupKFold(5).split(s,s.y,grp):
    pr[te]=IsotonicRegression(out_of_bounds="clip").fit(s.Jev.values[tr],s.y.values[tr]).predict(s.Jev.values[te])
def rel(p):
    b=np.clip((p*10).astype(int),0,9); d=pd.DataFrame({"b":b,"p":p,"y":s.y}).groupby("b").agg(p=("p","mean"),y=("y","mean"),n=("y","size")); return d
f,ax=plt.subplots(figsize=(5.2,4.6))
ax.plot([0,1],[0,1],color=INK2,ls=":",lw=1); ax.text(.62,.55,"perfect calibration",rotation=41,fontsize=8,color=INK2)
for p,lab,col,m in [(s.Jev.values,"Jev, raw probability",ORANGE,"o"),(pr,"Jev after isotonic recalibration (5-fold)",AQUA,"s")]:
    d=rel(p); ax.plot(d.p,d.y,marker=m,color=col,lw=2,ms=5,label=lab)
    if col==ORANGE:
        for _,q in d[d.p<.8].iterrows(): ax.text(q.p+.015,q.y-.045,f"n={int(q.n)}",fontsize=7,color=INK2)
ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="predicted probability the summary is faithful",ylabel="actual share faithful")
ax.xaxis.set_major_formatter(PercentFormatter(1)); ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend(loc="lower right",fontsize=8.5)
save(f,"fig_calibration")

# error types
fam=pd.read_csv(f"{R}/docs/research_leads/jev_judge_pilot/jev_by_error_type.csv")
morph={"verb_tense_swap","pronoun_reference_errors","hebrew_root_pattern_confusion","verb_gender_swap","construct_state_confusion","noun_gender_swap","morphological_connective_confusion","directional_preposition_swap","specificity_shift_errors","idiom_collocation_corruption"}
fam=fam[fam.n>=100].copy(); fam["grp"]=np.where(fam.error_type.isin(morph),0,1); fam=fam.sort_values(["grp","Jev"],ascending=[False,True]).reset_index(drop=True)
lab=lambda t:t.replace("_"," ").replace("hebrew root pattern confusion","root pattern (binyan) confusion")
f,ax=plt.subplots(figsize=(7,5.2))
for i,rw in fam.iterrows():
    ax.plot([rw.Jev,rw.MorphEvalHeb],[i,i],color="#d6d5cf",lw=2,zorder=1)
ax.scatter(fam.Jev,fam.index,color=ORANGE,s=36,zorder=2,label="Jev, zero-shot")
ax.scatter(fam.MorphEvalHeb,fam.index,color=BLUE,s=36,zorder=2,label="Fine-tuned NeoDictaBERT")
ax.set_yticks(fam.index,[lab(t) for t in fam.error_type]); ax.set(xlim=(.86,1.01),xlabel="corrupted summaries caught at 5% false alarms")
ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0)); ax.grid(axis="y",visible=False)
k=(fam.grp==1).sum(); ax.axhline(k-.5,color=INK2,lw=.8)
ax.text(.862,k-.9,"entity / number / fact swaps",fontsize=8.5,color=INK2,va="top"); ax.text(.862,len(fam)-.4,"Hebrew morphology & wording",fontsize=8.5,color=INK2,va="bottom")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,fontsize=9)
save(f,"fig_error_types")

# detection by part + length
f,ax=plt.subplots(1,2,figsize=(8,3.3),gridspec_kw={"width_ratios":[1,1.3]})
thr={m:np.quantile(s[s.y==1][m],.05) for m in ["MorphEvalHeb","Jev"]}
e=s[s.y==0]; parts=[("MAFAT-Aug","Native Hebrew,\ninjected errors"),("mFACT-He","Translated news,\nnatural errors")]
x=np.arange(2)
for j,(m,col,l) in enumerate([("MorphEvalHeb",BLUE,"Fine-tuned NeoDictaBERT"),("Jev",ORANGE,"Jev")]):
    v=[(e[e.part==p][m]<thr[m]).mean() for p,_ in parts]; ax[0].bar(x+(j-.5)*.36,v,.34,color=col,label=l)
    for xi,vi in zip(x+(j-.5)*.36,v): ax[0].text(xi,vi+.02,f"{vi:.0%}",ha="center",fontsize=9)
ax[0].set_xticks(x,[b for _,b in parts]); ax[0].set(ylim=(0,1.25),ylabel="errors caught at 5% false alarms"); ax[0].yaxis.set_major_formatter(PercentFormatter(1))
ax[0].set_title("(a) By benchmark part",fontsize=10,loc="left"); ax[0].grid(axis="x",visible=False); ax[0].legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,1.0),ncol=2)
mf=s[s.part=="mFACT-He"].copy(); mf["q"]=pd.qcut(mf.plen,4)
for m,col,mk in [("MorphEvalHeb",BLUE,"^"),("Jev",ORANGE,"o")]:
    v=[roc_auc_score(g.y,g[m]) for _,g in mf.groupby("q",observed=True)]; ax[1].plot(range(4),v,marker=mk,color=col,lw=2)
    for i,vi in enumerate(v): ax[1].text(i,vi+(.008 if m=="MorphEvalHeb" else -.017),f"{vi:.2f}",ha="center",fontsize=8.5,color=col)
qs=[g.plen.max() for _,g in mf.groupby("q",observed=True)]
ax[1].set_xticks(range(4),[f"≤{int(q):,}" for q in qs]); ax[1].set(ylim=(.86,1.02),xlabel="article length, characters (quartiles)",ylabel="AUC")
ax[1].set_title("(b) Translated news, by article length",fontsize=10,loc="left")
plt.tight_layout(); save(f,"fig_part_length")

# single error
t=pd.read_csv(f"{R}/paper/results/eval/single_edit_baselines_summary.csv"); j=pd.read_csv(f"{R}/docs/research_leads/jev_judge_pilot/jev_single_edit_summary.csv")
rows=[]
for m in ["MorphEvalHeb","FactCG","SummaC-ZS"]:
    for v in ["single","multi"]:
        q=t[(t.metric==m)&(t.version==v)].iloc[0]; rows.append((m,v,q.flagged,q.ci_lo,q.ci_hi))
for v in ["single","multi"]:
    q=j[j.version==v].iloc[0]; rows.append(("Jev",v,q.flagged,q.ci_lo,q.ci_hi))
d=pd.DataFrame(rows,columns=["m","v","f","lo","hi"]); ms=["MorphEvalHeb","Jev","FactCG","SummaC-ZS"]
nm={"MorphEvalHeb":"Fine-tuned\nNeoDictaBERT","Jev":"Jev","FactCG":"FactCG","SummaC-ZS":"SummaC-ZS"}
f,ax=plt.subplots(figsize=(7,3.4)); x=np.arange(4)
for k,(v,l,col) in enumerate([("multi","Summary with many errors",GRAY),("single","Same summary, ONE wrong word",ORANGE)]):
    dd=d[d.v==v].set_index("m").loc[ms]; xs=x+(k-.5)*.36
    ax.bar(xs,dd.f,.34,color=col,label=l,yerr=[dd.f-dd.lo,dd.hi-dd.f],ecolor=INK2,capsize=2,error_kw={"lw":.8})
    for xi,fv,hv in zip(xs,dd.f,dd.hi): ax.text(xi,hv+.03,f"{fv:.0%}",ha="center",fontsize=9)
ax.set_xticks(x,[nm[m] for m in ms]); ax.set(ylim=(0,1.15),ylabel="flagged at 5% false alarms"); ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(axis="x",visible=False); ax.legend(fontsize=8.5,loc="upper right")
save(f,"fig_single_error")

# histogram (companion)
f,ax=plt.subplots(1,2,figsize=(8,3),sharey=True)
for i,(p,l) in enumerate(parts):
    g=s[s.part==p]; bins=np.linspace(0,1,21)
    ax[i].hist(g[g.y==1].Jev,bins,color=AQUA,alpha=.75,label="faithful"); ax[i].hist(g[g.y==0].Jev,bins,color=ORANGE,alpha=.6,label="has an error")
    for z in (.3,.7): ax[i].axvline(z,color=INK2,ls=":",lw=.9)
    ax[i].set_title(l.replace("\n"," "),fontsize=10,loc="left"); ax[i].set_xlabel("Jev probability (noul)")
ax[0].set_ylabel("pairs"); ax[0].legend(fontsize=8.5)
plt.tight_layout(); save(f,"fig_hist")
