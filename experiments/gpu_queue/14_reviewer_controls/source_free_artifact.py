"""Can the erroneous and the corrected version of a real error be told apart WITHOUT the article?
If yes, the real-pair score of a verifier could come from the style of the LLM-written corrections and not from the source.
Classifiers are trained directly on (erroneous = 0, corrected = 1) sentences of the 179 real pairs, five folds grouped by article,
both versions of a pair in the same fold. CPU, minutes. Run in the data folder; optional argument: an encoder for frozen embeddings.
Writes source_free_artifact.json and prints the AUC of each classifier with an article-grouped bootstrap interval."""
import sys, json, numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
old = pd.read_csv("evq_real_pairs.csv"); new = pd.read_csv("real_new_test.csv")
d = pd.DataFrame(dict(doc=list(old.doc_id.astype(str)) + list(new.doc_id.astype(str)), sp=list(old.s_plus) + list(new.s_plus), sm=list(old.s_minus) + list(new.s_minus)))
auc = lambda c, e: float(((c[:, None] > e[None]) + .5 * (c[:, None] == e[None])).mean())
def cv(feats):      # feats(train_texts, test_texts) -> (Xtr, Xte)
    cor, err = np.zeros(len(d)), np.zeros(len(d))
    for tr, te in GroupKFold(5).split(d, groups=d.doc):
        Xtr, Xte = feats(list(d.sp.iloc[tr]) + list(d.sm.iloc[tr]), list(d.sp.iloc[te]) + list(d.sm.iloc[te]))
        m = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, [1] * len(tr) + [0] * len(tr)); p = m.predict_proba(Xte)[:, 1]; cor[te], err[te] = p[:len(te)], p[len(te):]
    return cor, err
def tfidf(analyzer, rng):
    def f(a, b): v = TfidfVectorizer(analyzer=analyzer, ngram_range=rng, sublinear_tf=True, min_df=2).fit(a); return v.transform(a), v.transform(b)
    return f
arms = {"character n-grams (2-5)": tfidf("char_wb", (2, 5)), "word n-grams (1-2)": tfidf("word", (1, 2))}
if len(sys.argv) > 1:      # frozen sentence embeddings of an encoder (mean of the last layer), no article
    import torch; from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True); enc = AutoModel.from_pretrained(sys.argv[1], trust_remote_code=True).eval(); cache = {}
    def embed(texts):
        out = []
        for t in texts:
            if t not in cache:
                with torch.no_grad(): e = tok(str(t), return_tensors="pt", truncation=True, max_length=256); cache[t] = enc(**e).last_hidden_state[0].mean(0).numpy()
            out.append(cache[t])
        return np.stack(out)
    arms["frozen encoder embeddings"] = lambda a, b: (embed(a), embed(b))
docs = sorted(set(d.doc)); idx = {x: np.where(d.doc.values == x)[0] for x in docs}; rng = np.random.default_rng(0); res = {}
for name, f in arms.items():
    cor, err = cv(f); bs = []
    for _ in range(2000): i = np.concatenate([idx[x] for x in rng.choice(docs, len(docs))]); bs.append(auc(cor[i], err[i]))
    res[name] = dict(auc=auc(cor, err), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), ranked=float((cor > err).mean() + .5 * (cor == err).mean()))
    print(f"{name:28s} AUC {res[name]['auc']:.3f} [{res[name]['lo']:.2f}, {res[name]['hi']:.2f}]  corrected above erroneous in {100 * res[name]['ranked']:.0f}% of the pairs")
json.dump(dict(pairs=len(d), articles=len(docs), results=res), open("source_free_artifact.json", "w"), indent=1)
