"""Leakage check on the training files of the RELEASED runs (gaps B1 and N6), verified against the server by MD5.

    ~/.cache/morphevalheb_env/bin/python3 check_leakage_released_runs.py "<finetune_datasets_update folder>" "<thesis data folder>"
        -> check_leakage_released_runs.txt, check_leakage_released_rows.csv

B1: 04122025/.../mergearticlesummarylevel/train.csv (18,238 rows), training file of the released binary verifier.
N6: 04122025/.../articleclaimlevel/train_cleaned.csv (43,326 rows), training file of the released article-level detector.
Pairs: whitespace-normalised full article + full summary. Articles: full article text, and doc_id where present.
"""
import os, re, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
U, T = sys.argv[1], sys.argv[2]; out = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); out.append(s)
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip()
def load(p, **kw):
    d = pd.read_csv(p, **kw); d["a"] = d.premise.map(norm); d["s"] = d.hypothesis.map(norm); d["k"] = d.a + "||" + d.s; return d
b = load(os.path.join(REPO, "thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv"))
b["part"] = b.doc_id.isna().map({True: "Natural", False: "Injected"})
tr = load(os.path.join(U, "6_server_04122025_verified/B1_mergearticlesummarylevel_train/combined.csv"))
va = load(os.path.join(T, "1a_binary_nli_011225_documented/validation.csv")); te = load(os.path.join(T, "1a_binary_nli_011225_documented/test.csv"))
P("=== B1: released verifier (run of 4 Dec 2025)")
P(f"train {len(tr)} rows, labels {tr.label.value_counts().to_dict()}, {tr.a.nunique()} distinct articles, {tr.doc_id.nunique()} doc_ids, duplicate pairs {int(tr.k.duplicated().sum())}")
P("sources:", tr.source.fillna("-").value_counts().to_dict() if "source" in tr else "-")
P("split hygiene | pairs train&test", len(set(tr.k) & set(te.k)), "| pairs train&validation", len(set(tr.k) & set(va.k)),
  "| test rows whose article is in train", int(te.a.isin(set(tr.a)).sum()), "of", len(te), "| distinct test articles in train", len(set(te.a) & set(tr.a)), "of", te.a.nunique(),
  "| validation rows whose article is in train", int(va.a.isin(set(tr.a)).sum()), "of", len(va))
P("             | test rows whose summary text is in train", int(te.s.isin(set(tr.s)).sum()), "| test rows whose summary is an 'original_hypothesis' in train", int(te.s.isin(set(tr.original_hypothesis.dropna().map(norm))).sum()) if "original_hypothesis" in tr else "-")
b["pair_in_train"] = b.k.isin(set(tr.k)); b["article_in_train"] = b.a.isin(set(tr.a)); b["summary_in_train"] = b.s.isin(set(tr.s))
b["docid_in_train"] = b.doc_id.astype(str).isin(set(tr.doc_id.dropna().astype(str)))
b["in_test"] = b.k.isin(set(te.k)); b["in_validation"] = b.k.isin(set(va.k))
P("benchmark pairs in train:", int(b.pair_in_train.sum()), "| in validation:", int(b.in_validation.sum()), "| in test:", int(b.in_test.sum()), "| in none:", int((~b.pair_in_train & ~b.in_validation & ~b.in_test).sum()))
for c in ("pair_in_train", "article_in_train", "docid_in_train", "summary_in_train"):
    P(f"benchmark rows by {c}:"); P(pd.crosstab([b.part, b.label, b.method.fillna("-")], b[c]).to_string())
P("outside-test benchmark rows (1,206) whose article is in train:", int((~b.in_test & b.article_in_train).sum()), "| by doc_id:", int((~b.in_test & b.docid_in_train).sum()))
inj = b[b.part == "Injected"]
P("Injected benchmark articles:", inj.doc_id.nunique(), "| with their article text in train:", inj[inj.article_in_train].doc_id.nunique(), "| with their doc_id in train:", inj[inj.docid_in_train].doc_id.nunique())
b.to_csv(os.path.join(HERE, "check_leakage_released_rows.csv"), columns=["part", "label", "method", "doc_id", "in_test", "in_validation", "pair_in_train", "article_in_train", "docid_in_train", "summary_in_train"], index=False)
P("\n=== N6: released article-level detector (claim-level run of 4 Dec 2025)")
n = pd.read_csv(os.path.join(U, "6_server_04122025_verified/N6_articleclaimlevel_train/train_cleaned.csv"), usecols=["premise", "label", "doc_id"])
n["a"] = n.premise.map(norm); nd = set(n.doc_id.astype(str)); na = set(n.a)
P(f"train {len(n)} rows, labels {n.label.value_counts().to_dict()}, {len(nd)} doc_ids")
for name in ("mafat_validation", "mafat_test"):
    x = pd.read_csv(os.path.join(T, "4_multilabel_setup2_claim_level", name + ".csv"), usecols=["doc_id"]); xs = set(x.doc_id.astype(str))
    P(f"{name}: {len(xs)} documents | also in train {len(xs & nd)} | rows from those {int(x.doc_id.astype(str).isin(nd).sum())} of {len(x)}")
P("Injected benchmark articles", inj.doc_id.nunique(), "| doc_id in the detector's train:", len(set(inj.doc_id.astype(str)) & nd), "| benchmark rows from those:", int(inj.doc_id.astype(str).isin(nd).sum()),
  "| by article text:", inj[inj.a.isin(na)].doc_id.nunique(), "articles")
open(os.path.join(HERE, "check_leakage_released_runs.txt"), "w").write("\n".join(out) + "\n")
