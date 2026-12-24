"""Does better retrieval raise detection on the real pairs? No training: only the evidence changes.
Usage (in the data folder): retrieval_variants.py <dense retriever hub id> name=<verifier folder> ...
Reads real_pairs_articles.csv (fid, premise, s_plus, s_minus). For each sentence of a pair the evidence is the top 3 article
sentences by: character n-gram TF-IDF (the paper's setting), a dense multilingual retriever, or the two ranks combined.
Last row, an upper bound that uses the correction: the evidence of the corrected sentence, with one sentence swapped in so that
it holds a corrected word whenever the article has one; both versions read this same evidence.
Reports, per retrieval and verifier: how often the corrected words are in the evidence, the flag rates of the erroneous and
corrected sentences, their AUC, and how often the erroneous sentence is scored below its correction."""
import os, sys, re, numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from sentences import split_sentences
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"); K = 3
d = pd.read_csv("real_pairs_articles.csv"); HUB = sys.argv[1]
dtok = AutoTokenizer.from_pretrained(HUB); dmod = AutoModel.from_pretrained(HUB).to(dev).eval()
def embed(texts, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            x = dtok(texts[i:i + bs], return_tensors="pt", truncation=True, max_length=256, padding=True).to(dev)
            out.append(torch.nn.functional.normalize(dmod(**x).last_hidden_state[:, 0].float(), dim=-1).cpu())      # first-token pooling, as BGE-M3 dense
    return torch.cat(out).numpy()
cache = {}
def article(a):
    if a not in cache:
        s = [x for x in split_sentences(a) if len(x.split()) >= 3] or [str(a)]
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(s); cache[a] = (s, v, v.transform(s), embed(s))
    return cache[a]
def ranks(a, q):
    s, v, m, e = article(a); lex = (m @ v.transform([q]).T).toarray().ravel(); den = e @ embed([q])[0]
    rl, rd = np.argsort(np.argsort(-lex)), np.argsort(np.argsort(-den))
    return s, {"char n-gram TF-IDF (paper)": -rl.astype(float), "dense": -rd.astype(float), "hybrid (sum of ranks)": -(rl + rd).astype(float)}
def top(s, score): return " ".join(s[i] for i in sorted(np.argsort(-score)[:K]))
EV = {}; ORACLE = "oracle (evidence of the corrected sentence, forced to hold a corrected word when the article has one; same for both versions)"; words = lambda t: re.findall(r"\w+", str(t))
for r in d.itertuples():
    for which, q in (("cor", r.s_plus), ("err", r.s_minus)):
        s, R = ranks(r.premise, q)
        for name, sc in R.items(): EV.setdefault(name, {}).setdefault(which, []).append(top(s, sc))
    w = [x for x in words(r.s_plus) if x not in words(r.s_minus)]; s, R = ranks(r.premise, r.s_plus); o = list(np.argsort(-R["char n-gram TF-IDF (paper)"])); keep = o[:K]
    has = [i for i in o if any(x in s[i] for x in w)]      # article sentences that hold a corrected word, best first
    if has and not set(has) & set(keep): keep = o[:K - 1] + [has[0]]      # the evidence of the corrected sentence, with one sentence swapped in when none holds a corrected word
    ev = " ".join(s[i] for i in sorted(keep))
    for which in ("cor", "err"): EV.setdefault(ORACLE, {}).setdefault(which, []).append(ev)      # upper bound: uses the correction, and both versions read this same evidence
def covered(sp, sm, ev): w = [x for x in words(sp) if x not in words(sm)]; return bool(w) and any(x in ev for x in w)      # at least one corrected word is in the evidence of the corrected sentence (as evidence_coverage_split.py)
auc = lambda pos, neg: float(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]))
print(f"Dense retriever: {HUB}. {len(d)} sentence pairs of the real errors, top {K} article sentences.\n\n| Verifier | Retrieval | Corrected words in the evidence | Err / corr flagged | AUC | Err below corr |\n|---|---|---|---|---|---|")
del dmod
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1); tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True); model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float32).to(dev).eval()
    def score(E, S, bs=16):
        o = []
        with torch.no_grad():
            for i in range(0, len(E), bs): o += torch.softmax(model(**tok([str(x) for x in E[i:i + bs]], [str(x) for x in S[i:i + bs]], return_tensors="pt", truncation="only_first", max_length=512, padding=True).to(dev)).logits.float(), -1)[:, 1].tolist()
        return np.array(o)
    for rname, ev in EV.items():
        cor, err = score(ev["cor"], list(d.s_plus)), score(ev["err"], list(d.s_minus)); cov = np.mean([covered(a, b, e) for a, b, e in zip(d.s_plus, d.s_minus, ev["cor"])])
        pd.DataFrame(dict(fid=d.fid, cor=cor, err=err)).to_csv(f"retrieval_{name}_{rname.split()[0]}.csv", index=False)
        print(f"| {name} | {rname} | {100 * cov:.0f}% | {100 * (err < .5).mean():.0f} / {100 * (cor < .5).mean():.0f} | {auc(cor, err):.2f} | {100 * (err < cor).mean():.0f}% |", flush=True)
    del model
