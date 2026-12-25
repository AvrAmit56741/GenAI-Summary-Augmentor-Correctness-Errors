"""No-model check: words of a summary sentence that are absent from the article in that exact form.
near-miss = absent word that has a close relative in the article (same consonant skeleton after removing clitic prefixes, or small edit distance): a candidate morphological change.
novel = absent word with no close relative."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import re, numpy as np, pandas as pd, difflib
D = ROOT + "/thesisdatasets/finetune_datasets/9_sentence_pairs/"
words = lambda t: [w for w in re.findall(r"[\u0590-\u05FF\"']+|\d+(?:[.,]\d+)?%?", str(t)) if len(w) >= 2]
PRE = "ושהבכלמ"
def core(w):
    w = w.replace('"', "").replace("'", "")
    while len(w) > 3 and w[0] in PRE: w = w[1:]
    return w
def skel(w):
    w = core(w); w = re.sub(r"[ויהת]", "", w[:1]) + re.sub(r"[וי]", "", w[1:])       # drop matres and a first binyan/tense letter
    return re.sub(r"(ים|ות|ה|ת|ו|י|נו|תי|תם|תן)$", "", w) if len(w) > 3 else w
def feats(article, sent):
    A = set(words(article)); C = {core(w) for w in A}; S = {}
    for w in A: S.setdefault(skel(w), set()).add(w)
    exact = near = novel = num = 0; nm = []
    for w in words(sent):
        if w in A or core(w) in C and False: exact += 1; continue
        if w in A: continue
        if re.match(r"\d", w): num += 1; nm.append(w); continue
        if core(w) in C: near += 1; nm.append(w + "~clitic"); continue                       # same word, another prefix (direction, conjunction)
        k = skel(w)
        if len(k) >= 2 and k in S: near += 1; nm.append(w + "~" + next(iter(S[k]))); continue  # same skeleton, another form
        novel += 1
    return dict(near=near, novel=novel, num=num, nm=nm)
real = pd.read_csv(D + "sent_real_pairs.csv"); R = []
for r in real.itertuples():
    e, c = feats(r.premise, r.hypothesis), feats(r.premise, r.original_hypothesis)
    R.append(dict(fid=r.finding_id, family=r.family, edit=r.edit, e_near=e["near"] + e["num"], c_near=c["near"] + c["num"], e_novel=e["novel"], c_novel=c["novel"], e_nm=e["nm"], c_nm=c["nm"]))
R = pd.DataFrame(R); n = len(R)
for name, a, b in (("near-miss or absent number", R.e_near, R.c_near), ("novel words", R.e_novel, R.c_novel), ("all absent words", R.e_near + R.e_novel, R.c_near + R.c_novel)):
    print(f"{name}: erroneous has more {np.mean(a > b):.3f}, equal {np.mean(a == b):.3f}, fewer {np.mean(a < b):.3f} | mean per sentence erroneous {a.mean():.2f} corrected {b.mean():.2f} | sentences with at least one: erroneous {np.mean(a > 0):.3f} corrected {np.mean(b > 0):.3f}")
R.to_csv("nearmiss_real.csv", index=False)
for r in R.head(14).itertuples(): print(r.fid, "|", str(r.edit)[:40], "| ERR", r.e_nm, "| COR", r.c_nm)
