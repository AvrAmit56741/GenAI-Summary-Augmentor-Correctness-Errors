"""Companion-only figures: proper scoring rule, isotonic PAV worked example, 5%-false-alarm threshold, grouped bootstrap."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
R="/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors"
OUT=os.path.dirname(os.path.abspath(__file__))
BLUE,ORANGE,AQUA,GRAY,INK,INK2="#2a78d6","#eb6834","#1baf7a","#a3a29c","#1d1c1a","#52514e"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.edgecolor":INK2,"axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,
 "axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e5e0","grid.linewidth":.6,"axes.axisbelow":True,"legend.frameon":False,
 "figure.facecolor":"white","savefig.facecolor":"white"})
def save(f,n): f.savefig(f"{OUT}/{n}.png",dpi=200,bbox_inches="tight",pad_inches=.15); plt.close(f); print(n)

# 1. Proper scoring rule: expected score vs reported q, true p = 0.7 (illustrative)
p=.7; q=np.linspace(.01,.99,300)
brier=p*(1-q)**2+(1-p)*q**2
logl=-(p*np.log(q)+(1-p)*np.log(1-q))
f,ax=plt.subplots(1,2,figsize=(8.4,3.4))
for a,y,name in [(ax[0],brier,"Expected Brier score"),(ax[1],logl,"Expected log loss")]:
    a.plot(q,y,color=BLUE,lw=2); a.axvline(p,color=ORANGE,ls="--",lw=1.2)
    i=np.argmin(y); a.scatter([q[i]],[y[i]],color=ORANGE,zorder=3)
    a.set_xlabel("Reported probability q"); a.set_title(name+" when the true rate is 0.7",fontsize=10,color=INK)
for qq,(tx,ty) in {.5:(.12,.42),.7:(.52,.06),.9:(.80,.45)}.items():
    b=p*(1-qq)**2+(1-p)*qq**2
    ax[0].annotate(f"q={qq}: {b:.3f}",(qq,b),xytext=(tx,ty),fontsize=8.5,color=INK2,arrowprops=dict(arrowstyle="-",color=GRAY,lw=.8))
ax[0].set_ylim(0,.75); ax[1].set_ylim(0,2.2)
save(f,"fig_proper")

# 2. Isotonic regression (pool adjacent violators), 8 toy points (illustrative)
x=np.array([.10,.20,.30,.35,.50,.60,.80,.90]); y=np.array([0,1,0,1,1,0,1,1])
iso=IsotonicRegression(out_of_bounds="clip").fit(x,y); fx=iso.predict(x)
f,ax=plt.subplots(figsize=(6.6,3.6))
ax.scatter(x,y,color=INK2,zorder=3,label="label y (1 = faithful)")
ax.step(x,fx,where="post",color=ORANGE,lw=2,label="isotonic fit")
ax.plot([0,1],[0,1],color=GRAY,ls=":",lw=1,label="raw score taken at face value")
for xi,fi in zip(x,fx): ax.annotate(f"{fi:.2f}",(xi,fi),xytext=(0,7),textcoords="offset points",ha="center",fontsize=8.5,color=ORANGE)
ax.set_xlabel("Raw score (Jev noul)"); ax.set_ylabel("Calibrated P(faithful)"); ax.set_xlim(0,1); ax.set_ylim(-.08,1.12)
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.2),ncol=3,fontsize=8.5)
save(f,"fig_pav")
print("PAV fit:",dict(zip(x,fx.round(3))))

# 3. Detection at 5% false alarms on the translated part (measured)
s=pd.read_csv(f"{R}/paper/results/eval/scores.csv")
g=s[s.part=="mFACT-He"]; thr=np.quantile(g[g.y==1].Jev,.05)
det=(g[g.y==0].Jev<thr).mean(); fa=(g[g.y==1].Jev<thr).mean()
bins=np.linspace(0,1,41)
f,ax=plt.subplots(figsize=(7,3.4))
ax.hist(g[g.y==1].Jev,bins,color=AQUA,alpha=.75,label=f"faithful (n={int((g.y==1).sum())})")
ax.hist(g[g.y==0].Jev,bins,color=ORANGE,alpha=.6,label=f"corrupted (n={int((g.y==0).sum())})")
ax.axvline(thr,color=INK,lw=1.4)
ax.text(thr+.01,ax.get_ylim()[1]*.9,f"threshold {thr:.2f}\n= 5th percentile of faithful",fontsize=8.5,color=INK)
ax.set_xlabel("Jev P(yes = faithful)"); ax.set_ylabel("pairs"); ax.legend(loc="upper right",fontsize=8.5)
ax.set_title(f"Translated news: below the line = flagged. Caught {det:.1%} of corrupted, {fa:.1%} false alarms",fontsize=10,color=INK)
save(f,"fig_threshold")

# 4. Paired bootstrap grouped by article (measured)
s["grp"]=np.where(s.doc_id.notna(),s.doc_id.astype(str),"u"+s.uid.astype(str))
rng=np.random.default_rng(0); res={}
for name,gg in [("Native Hebrew (MAFAT-Aug)",s[s.part=="MAFAT-Aug"]),("Translated news (mFACT-He)",s[s.part=="mFACT-He"])]:
    ug,inv=np.unique(gg.grp.values,return_inverse=True); idx=[np.where(inv==k)[0] for k in range(len(ug))]; d=[]
    for _ in range(1000):
        i=np.concatenate([idx[k] for k in rng.integers(0,len(ug),len(ug))])
        d.append(roc_auc_score(gg.y.values[i],gg.MorphEvalHeb.values[i])-roc_auc_score(gg.y.values[i],gg.Jev.values[i]))
    res[name]=(np.array(d),len(ug))
f,ax=plt.subplots(figsize=(7,3.3))
for (name,(d,n)),c in zip(res.items(),[BLUE,ORANGE]):
    lo,hi=np.percentile(d,[2.5,97.5]); ax.hist(d,40,color=c,alpha=.6,label=f"{name}: mean {d.mean():+.3f}, 95% CI [{lo:.3f}, {hi:.3f}], {n} groups")
    ax.axvline(lo,color=c,ls=":",lw=1); ax.axvline(hi,color=c,ls=":",lw=1)
ax.axvline(0,color=INK,lw=1.2); ax.text(.001,ax.get_ylim()[1]*.92,"no difference",fontsize=8.5,color=INK)
ax.set_xlabel("AUC(fine-tuned encoder) minus AUC(Jev), per resample"); ax.set_ylabel("resamples (of 1,000)")
ax.legend(loc="upper center",bbox_to_anchor=(.5,-.22),fontsize=8.5)
save(f,"fig_bootstrap")
