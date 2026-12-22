"""Leakage check (gaps B1/B2/G2): where do the 4,024 benchmark pairs sit relative to the verifier's training data?

    ~/.cache/morphevalheb_env/bin/python3 check_leakage.py "<folder with the training datasets>"  -> check_leakage.txt

Folder layout as in the author's "thesis thesis data data" export: 1a_binary_nli_011225_documented (run of 1-2 Dec
2025: 8,081 / 2,239 / 2,918) and 1b_binary_nli_171225 (run of 17 Dec 2025: 24,168 / 3,904 / 4,836).
Pairs are matched on the whitespace-normalised full article and full summary; articles on the full article;
summaries on the full summary.
"""
import os, re, sys
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
D = sys.argv[1]; out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip()
def load(p):
    d = pd.read_csv(p); d["a"] = d.premise.map(norm); d["s"] = d.hypothesis.map(norm); d["k"] = d.a + "||" + d.s; return d
b = load(os.path.join(REPO, "thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv"))
b["part"] = b.doc_id.isna().map({True: "Natural", False: "Injected"})
pred = pd.read_csv(os.path.join(REPO, "paper/results/hf/NLI-hebrew-binary-correctness-metric/predictions.csv"))
P("benchmark", len(b), b.part.value_counts().to_dict(), "| duplicate pairs inside the benchmark:", int(b.k.duplicated().sum()))
for run in ("1a_binary_nli_011225_documented", "1b_binary_nli_171225"):
    P("\n=====", run)
    sp = {n: load(os.path.join(D, run, n + ".csv")) for n in ("train", "validation", "test")}
    for n, d in sp.items():
        P(f"{n}: {len(d)} rows, {d.a.nunique()} articles, labels {d.label.value_counts().to_dict()}, duplicate pairs {int(d.k.duplicated().sum())}")
    tr, va, te = sp["train"], sp["validation"], sp["test"]
    P("split hygiene | pairs train&test", len(set(tr.k) & set(te.k)), "| pairs train&val", len(set(tr.k) & set(va.k)), "| pairs val&test", len(set(va.k) & set(te.k)))
    P("             | articles train&test", len(set(tr.a) & set(te.a)), "of", te.a.nunique(), "test articles | articles train&val", len(set(tr.a) & set(va.a)), "| articles val&test", len(set(va.a) & set(te.a)))
    P("             | test rows whose article is in train:", int(te.a.isin(set(tr.a)).sum()), "| test rows whose summary text is in train:", int(te.s.isin(set(tr.s)).sum()))
    where = pd.Series("none", index=b.index)
    for n in ("test", "validation", "train"):          # train wins if a pair is in several
        where[b.k.isin(set(sp[n].k))] = n
    b["where_" + run[:2]] = where
    P("benchmark pairs by split (exact pair):"); P(pd.crosstab([b.part, b.label, b.method.fillna("-")], where).to_string())
    P("benchmark rows whose ARTICLE is in train:"); P(pd.crosstab([b.part, b.label], b.a.isin(set(tr.a))).to_string())
    P("benchmark rows whose SUMMARY text is in train:"); P(pd.crosstab([b.part, b.label], b.s.isin(set(tr.s))).to_string())
    P("benchmark rows whose ARTICLE is in validation:"); P(pd.crosstab([b.part, b.label], b.a.isin(set(va.a))).to_string())
    if len(te) == len(pred):
        k200 = lambda d, a, s: d[a].map(lambda x: norm(x)[:150]) + "||" + d[s].map(norm)
        same = set(k200(te, "premise", "hypothesis")) == set(k200(pred, "premise", "hypothesis"))
        P("released predictions.csv has", len(pred), "rows; same pairs as this test.csv:", same, "| columns", list(pred.columns))
b.to_csv(os.path.join(HERE, "check_leakage_benchmark_rows.csv"), columns=["part", "label", "method", "doc_id", "where_1a", "where_1b"], index=False)
open(os.path.join(HERE, "check_leakage.txt"), "w").write("\n".join(out) + "\n")
