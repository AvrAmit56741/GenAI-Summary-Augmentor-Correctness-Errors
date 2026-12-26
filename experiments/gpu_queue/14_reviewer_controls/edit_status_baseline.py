"""Can four-row items be solved by detecting which inputs were EDITED, without relating the sentence to the evidence?
In a four-row item the supported rows are (original evidence, faithful sentence) and (edited evidence, injected sentence): the label is 1
exactly when both inputs have the same edit status. This script trains two detectors that never see the other input,
  p_E = P(evidence is the edited copy | evidence),   p_s = P(sentence is the injected one | sentence),
on the training articles and scores the held-out four-row items with  p_match = p_E * p_s + (1 - p_E) * (1 - p_s).
A two-sources AUC near 0.5 for p_match means the edit status of the two inputs does not give the label away.
CPU, minutes. Run in the data folder; optional argument: an encoder for frozen embeddings. Writes edit_status_baseline.json."""
import sys, json, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
tr = pd.read_csv("evq_train.csv"); va = pd.read_csv("evq_validation.csv")
tq = tr[tr.E_cf.notna()].drop_duplicates(["doc_id", "s_plus", "s_minus"]); vq = va[va.E_cf.notna()].drop_duplicates(["doc_id", "s_plus", "s_minus"])
assert not set(tq.doc_id) & set(vq.doc_id), "training and held-out items share articles"
auc = lambda pos, neg: float(((pos[:, None] > neg[None]) + .5 * (pos[:, None] == neg[None])).mean())
def fit(feats, pos_tr, neg_tr):      # returns a function text list -> P(edited)
    v = feats(list(pos_tr) + list(neg_tr)); m = LogisticRegression(max_iter=3000).fit(v(list(pos_tr) + list(neg_tr)), [1] * len(pos_tr) + [0] * len(neg_tr)); return lambda t: m.predict_proba(v(list(t)))[:, 1]
def tfidf(analyzer, rng):
    def f(texts): v = TfidfVectorizer(analyzer=analyzer, ngram_range=rng, sublinear_tf=True, min_df=2).fit(texts); return v.transform
    return f
arms = {"character n-grams (2-5)": tfidf("char_wb", (2, 5)), "word n-grams (1-2)": tfidf("word", (1, 2))}
if len(sys.argv) > 1:
    import torch; from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True); enc = AutoModel.from_pretrained(sys.argv[1], trust_remote_code=True).eval(); dev = "cuda" if torch.cuda.is_available() else "cpu"; enc.to(dev); cache = {}
    def embed(texts):
        for t in texts:
            if t not in cache:
                with torch.no_grad(): e = tok(str(t), return_tensors="pt", truncation=True, max_length=768).to(dev); cache[t] = enc(**e).last_hidden_state[0].mean(0).float().cpu().numpy()
        return np.stack([cache[t] for t in texts])
    arms["frozen encoder embeddings"] = lambda texts: embed
res = {}
for name, f in arms.items():
    pE = fit(f, tq.E_cf, tq.E); ps = fit(f, tq.s_minus, tq.s_plus)
    e0, e1, s0, s1 = pE(vq.E), pE(vq.E_cf), ps(vq.s_plus), ps(vq.s_minus); match = lambda e, s: e * s + (1 - e) * (1 - s)
    a, b, c, dd = match(e0, s0), match(e0, s1), match(e1, s1), match(e1, s0)      # supported: a, c; unsupported: b, dd
    res[name] = dict(two_sources_auc=auc(np.r_[a, c], np.r_[dd, b]), evidence_detector_auc=auc(e1, e0), sentence_detector_auc=auc(s1, s0), preference_reverses=float(((a > b) & (c > dd)).mean()), n=len(vq))
    print(f"{name:28s} edit-status match: two-sources AUC {res[name]['two_sources_auc']:.3f}, verdict reverses {100 * res[name]['preference_reverses']:.0f}% | detector of edited evidence AUC {res[name]['evidence_detector_auc']:.2f}, of injected sentence AUC {res[name]['sentence_detector_auc']:.2f} | held-out items {len(vq)}, training items {len(tq)}")
json.dump(res, open("edit_status_baseline.json", "w"), indent=1)
