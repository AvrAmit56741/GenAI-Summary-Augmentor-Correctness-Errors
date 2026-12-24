"""Collect: seeds of the injected-only training; out-of-fold results of training with real sentences / real pairs. In-scope = declared families."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import json, glob, os, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
R = json.load(open("real_pair_reading.json")); SCOPE = set(R["clear_factual"]) | set(R["language_form_in_declared_family"])
def gap(d, m=None, nb=4000):
    s = d if m is None else d[m]; f = s.fid.unique(); rs = np.random.RandomState(0); g = []
    for _ in range(nb):
        x = pd.concat([s[s.fid == k] for k in rs.choice(f, len(f))]); g.append((x.err < .5).mean() - (x.cor < .5).mean())
    return f"erroneous {100*(s.err<.5).mean():.0f}% corrected {100*(s.cor<.5).mean():.0f}% gap {100*((s.err<.5).mean()-(s.cor<.5).mean()):+.0f} [{100*np.percentile(g,2.5):.0f}, {100*np.percentile(g,97.5):.0f}] n={len(f)}"
last = lambda d, pat: sorted(glob.glob(f"{d}/{pat}"), key=lambda x: int(x.split("step")[1].split(".")[0]))[-1]
print("## injected-only training, by seed (real data never trained on)")
for d in ["gate_rel", "gate_seed13", "gate_seed7"]:
    if not glob.glob(f"{d}/real_scores_step3000.csv"): continue
    x = pd.read_csv(f"{d}/real_scores_step3000.csv"); lg = [json.loads(l) for l in open(f"{d}/log.jsonl")][-1]
    print(d, "| two sources AUC %.2f" % lg["val_quads"]["same_sentence_two_sources_auc"], "| all:", gap(x), "| IN SCOPE:", gap(x, x.fid.isin(SCOPE)), "| out:", gap(x, ~x.fid.isin(SCOPE)))
for arm, title in (("enc_realsent_fold", "## + real sentences of the other folds (out-of-fold)"), ("enc_real_fold", "## + real pairs of the other folds (out-of-fold)")):
    P, Sn = [], []
    for k in range(5):
        d = f"{arm}{k}"
        if not os.path.exists(f"{d}/log.jsonl") or len(open(f"{d}/log.jsonl").readlines()) < 2: continue
        x = pd.read_csv(last(d, "real_scores_step*.csv")); P.append(x[x.fold == k])
        if glob.glob(f"{d}/real_sent_heldout_step*.csv"): Sn.append(pd.read_csv(last(d, "real_sent_heldout_step*.csv")))
    if not P: continue
    x = pd.concat(P); print(title, "| folds", len(P)); print("  real pairs  all:", gap(x), "| IN SCOPE:", gap(x, x.fid.isin(SCOPE)), "| out:", gap(x, ~x.fid.isin(SCOPE)))
    if Sn:
        s = pd.concat(Sn); print(f"  real sentences: n {len(s)} errors {int(s.y.sum())} AUC {roc_auc_score(s.y, -s.p):.3f} | flagged: erroneous {100*(s.p[s.y==1]<.5).mean():.0f}% other {100*(s.p[s.y==0]<.5).mean():.0f}%")
        t1 = n = 0
        for _, g in s.groupby("sid"):
            if g.y.sum() and len(g) >= 4: n += 1; t1 += g.y.values[g.p.values.argmin()]
        print(f"  lowest sentence of a summary is a recorded error: {100*t1/n:.1f}% of {n} summaries")
        s.to_csv(arm + "_oof_sentences.csv", index=False)
    x.to_csv(arm + "_oof_pairs.csv", index=False)
