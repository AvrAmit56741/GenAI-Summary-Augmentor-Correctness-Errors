"""Reviewer audit (2026-12-22): how the 4,024-pair benchmark relates to the binary verifier's own 2,918-pair test split.

    ~/.cache/morphevalheb_env/bin/python3 paper/results/eval/check_benchmark_split.py

Matches pairs by (first 150 chars of the article, full summary); the released predictions.csv truncates the
article to 200 chars, so a full-article match is not possible. Prints the overlap, the composition of the pairs
outside the test split, the rewrite/original document counts, the families-per-negative distribution, the share
of cross-part comparisons in the pooled AUC, and AUCs restricted to the pairs known to be in the test split.
The training and validation files are on the GPU server only, so this script cannot say where the pairs
outside the test split came from.
"""
import os, re
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
norm = lambda s: re.sub(r"\s+", " ", str(s)).strip()
key = lambda d: d.premise.map(lambda x: norm(x)[:150]) + "||" + d.hypothesis.map(norm)
c = pd.read_csv(os.path.join(REPO, "thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv"))
p = pd.read_csv(os.path.join(REPO, "paper/results/hf/NLI-hebrew-binary-correctness-metric/predictions.csv"))
cols = [x for x in pd.read_csv(os.path.join(REPO, "paper/results/eval/scores.csv"), nrows=1).columns if not x.startswith("setup")]
s = pd.read_csv(os.path.join(REPO, "paper/results/eval/scores.csv"), usecols=cols)
assert len(c) == len(s) and (s.y.values == (c.label == "entailment").astype(int).values).all()
c["part"] = c.doc_id.isna().map({True: "Natural", False: "Injected"})
c["in_test"] = key(c).isin(set(key(p)))
s["in_test"] = c.in_test.values
print("benchmark", len(c), "| verifier test split", len(p), "| benchmark pairs found in the test split", int(c.in_test.sum()))
print("test-split rows not in the benchmark:", int((~key(p).isin(set(key(c)))).sum()))
c["kind"] = c.method.fillna("original or negative")
print(c.groupby(["part", "label", "kind", "in_test"]).size().to_string())
i = c[(c.part == "Injected") & (c.label == "entailment")]
o, r = set(i[i.method.isna()].doc_id), set(i[i.method.notna()].doc_id)
print("Injected: original references", int(i.method.isna().sum()), "from", len(o), "articles | rewrites", int(i.method.notna().sum()),
      "from", len(r), "articles | rewrite articles with no original in the benchmark", len(r - o))
neg = s[(s.part == "MAFAT-Aug") & (s.y == 0)]
k = neg.error_types.fillna("").map(lambda x: len({t.strip() for t in re.sub(r"[\[\]']", "", str(x)).split(",") if t.strip()}))
print("negatives", len(neg), "| median families", k.median(), "| single-family", int((k == 1).sum()))
a = s.groupby(["part", "y"]).size()
cross = a["MAFAT-Aug", 1] * a["mFACT-He", 0] + a["mFACT-He", 1] * a["MAFAT-Aug", 0]
total = int((s.y == 1).sum()) * int((s.y == 0).sum())
print(f"pooled AUC: {total:,} positive-negative comparisons, {100 * cross / total:.1f}% across the two parts")
for m in ["MorphEvalHeb", "Jev", "FineSurE", "FactCG", "ENFS", "SummaC-ZS"]:
    out = [m]
    for name, g in [("all", s), ("in-test", s[s.in_test]), ("in-test Injected", s[s.in_test & (s.part == "MAFAT-Aug")]),
                    ("in-test Natural", s[s.in_test & (s.part == "mFACT-He")]), ("outside-test Natural", s[~s.in_test & (s.part == "mFACT-He")])]:
        h = g.dropna(subset=[m]); out.append(f"{name} {roc_auc_score(h.y, h[m]):.3f} (n={len(h)})")
    print(" | ".join(out))
