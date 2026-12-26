"""Evidence-focused 2x2 data: (evidence, sentence) rows where the label depends only on the evidence.
For an injected pair (s_plus faithful, s_minus with an edit) and evidence E retrieved from the article:
  (E, s_plus)=1, (E, s_minus)=0; and when the faithful words occur in E, E' = E with them replaced by the injected words:
  (E', s_minus)=1, (E', s_plus)=0."""
import os
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
import sys, re, difflib, json, numpy as np, pandas as pd
sys.path.insert(0, ROOT + "/experiments/gpu_queue/common")
from sentences import split_sentences
from sklearn.feature_extraction.text import TfidfVectorizer
D = ROOT + "/thesisdatasets/finetune_datasets/9_sentence_pairs/"
K = int(os.environ.get("K", "3"))      # evidence sentences per summary sentence (K=6: the wider-evidence runs)
_cache = {}
def art(article):
    if article not in _cache:
        s = [x for x in split_sentences(article) if len(x.split()) >= 3] or [str(article)]
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(s); _cache[article] = (s, v, v.transform(s))
    return _cache[article]
MODE = os.environ.get("EVIDENCE", "top")   # top: the K retrieved sentences; article: the whole article; focus_article: the K retrieved sentences, then the whole article
def evidence(article, query, k=K):
    s, v, m = art(article); sim = (m @ v.transform([query]).T).toarray().ravel(); top = sorted(np.argsort(-sim)[:k])
    focus = " ".join(s[i] for i in top)
    return focus if MODE == "top" else " ".join(s) if MODE == "article" else focus + " || " + " ".join(s)
def spans(a, b):
    """(faithful words, injected words) for every replaced span."""
    A, B = a.split(), b.split(); out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes():
        if tag == "replace": out.append((" ".join(A[i1:i2]), " ".join(B[j1:j2])))
        elif tag != "equal": out.append(None)          # insertion or deletion: no counterfactual
    return out
strip = lambda w: re.sub(r"^[\W_]+|[\W_]+$", "", w)
def counterfactual(E, sp):
    """E with every faithful span replaced by the injected one; None when a span is missing from E or not a replacement."""
    if not sp or any(x is None for x in sp): return None
    out = E
    for a, b in sp:
        a, b = strip(a), strip(b)
        if len(a) < 3 or not b or a not in out: return None
        out = out.replace(a, b)
    return out
def build(name, real=False):
    d = pd.read_csv(D + name); rows = []; st = dict(pairs=0, quads=0)
    if "original_hypothesis" in d: d = d[d.original_hypothesis.notna() & (d.original_hypothesis != d.hypothesis)]
    for i, r in enumerate(d.itertuples()):
        sp_, sm_ = str(r.original_hypothesis), str(r.hypothesis)     # faithful, erroneous
        E = evidence(r.premise, sp_ if not real else sp_)            # shared evidence, retrieved with the faithful sentence
        Em = evidence(r.premise, sm_)                                # evidence retrieved with the erroneous sentence (deployment)
        base = dict(pid=i, doc_id=r.doc_id, s_plus=sp_, s_minus=sm_, E=E, E_minus=Em, fold=getattr(r, "fold", -1), fid=getattr(r, "finding_id", -1),
                    family=getattr(r, "family", getattr(r, "error_types", "")), k=getattr(r, "neg_type", ""))
        base["E_cf"] = counterfactual(E, spans(sp_, sm_)) if not real else None
        st["pairs"] += 1; st["quads"] += base["E_cf"] is not None; rows.append(base)
    out = pd.DataFrame(rows); out.to_csv(name.replace("sent_", "evq_"), index=False); print(name, st, "median evidence words", int(out.E.str.split().str.len().median()), "same evidence for both sentences", float((out.E == out.E_minus).mean()).__round__(3))
if __name__ == "__main__":
    build("sent_train.csv"); build("sent_validation.csv"); build("sent_real_pairs.csv", real=True)
