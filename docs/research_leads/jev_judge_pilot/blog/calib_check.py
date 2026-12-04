"""Calibration check (verifies the post's recalibration advice on the real data).
Isotonic vs sigmoid (Platt on logit(noul)), out-of-fold with GroupKFold(5) by article; and a label-budget curve:
fit the calibrator on N random training-fold groups' pairs, score ECE on the held-out fold. Writes calib_check.txt."""
import numpy as np, pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
R="/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors"
s=pd.read_csv(f"{R}/paper/results/eval/scores.csv")
grp=np.where(s.doc_id.notna(),s.doc_id.astype(str),"u"+s.uid.astype(str))
x=s.Jev.values; y=s.y.values; z=np.log(np.clip(x,1e-4,1-1e-4)/np.clip(1-x,1e-4,1))
def ece(p,y,k=10):
    b=np.clip((p*k).astype(int),0,k-1); return sum(abs(p[b==i].mean()-y[b==i].mean())*(b==i).mean() for i in range(k) if (b==i).any())
def iso(tr,te): return IsotonicRegression(out_of_bounds="clip").fit(x[tr],y[tr]).predict(x[te])
def sig(tr,te): return LogisticRegression(C=1e6).fit(z[tr,None],y[tr]).predict_proba(z[te,None])[:,1]
L=[]; out=lambda *a:(print(*a),L.append(" ".join(map(str,a))))
folds=list(GroupKFold(5).split(s,y,grp))
out(f"raw: ECE {ece(x,y):.3f}  Brier {brier_score_loss(y,x):.3f}  AUC {roc_auc_score(y,x):.4f}")
for name,f in [("isotonic",iso),("sigmoid",sig)]:
    p=np.zeros(len(s))
    for tr,te in folds: p[te]=f(tr,te)
    out(f"{name} (all labels, 5-fold OOF): ECE {ece(p,y):.3f}  Brier {brier_score_loss(y,p):.3f}  AUC {roc_auc_score(y,p):.4f}  distinct values {len(np.unique(p))}")
rng=np.random.default_rng(0)
out("\nlabel budget: ECE on held-out fold, mean over 5 folds x 20 draws (calibrator fit on N random labeled pairs)")
for n in [50,100,200,300,500,1000,2000]:
    r={"isotonic":[],"sigmoid":[]}
    for tr,te in folds:
        for _ in range(20):
            sub=rng.choice(tr,min(n,len(tr)),replace=False)
            if y[sub].min()==y[sub].max(): continue
            r["isotonic"].append(ece(iso(sub,te),y[te])); r["sigmoid"].append(ece(sig(sub,te),y[te]))
    out(f"N={n:5d}: isotonic {np.mean(r['isotonic']):.3f}  sigmoid {np.mean(r['sigmoid']):.3f}")
open("calib_check.txt","w").write("\n".join(L)+"\n")

# figure: label budget
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
rows=[l for l in L if l.startswith("N=")]
import re
P=[re.findall(r"[\d.]+",l) for l in rows]; N=[int(a[0]) for a in P]; I=[float(a[1]) for a in P]; S=[float(a[2]) for a in P]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.grid":True,"grid.color":"#e6e5e0"})
f,ax=plt.subplots(figsize=(6.6,3.5))
ax.axhline(.104,color="#eb6834",ls="--",lw=1.2); ax.text(55,.096,"raw Jev probabilities: ECE 0.104",fontsize=8.5,color="#eb6834")
ax.plot(N,S,marker="o",color="#2a78d6",lw=2,label="sigmoid / Platt scaling")
ax.plot(N,I,marker="s",color="#1baf7a",lw=2,label="isotonic regression")
ax.set_xscale("log"); ax.set_xticks(N,[str(n) for n in N]); ax.set_ylim(0,.115)
ax.set_xlabel("labeled pairs used to fit the calibrator"); ax.set_ylabel("ECE on held-out articles")
ax.legend(loc="center right",fontsize=8.5,frameon=False)
f.savefig("fig_budget.png",dpi=200,bbox_inches="tight",pad_inches=.15,facecolor="white")
