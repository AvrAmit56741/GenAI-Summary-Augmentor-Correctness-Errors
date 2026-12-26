"""All real pairs with ONE evidence passage for both versions (identical input for the erroneous and the corrected sentence).
The evidence is retrieved with the words the two versions share, so neither version gets an evidence advantage from its own wording.
Run in the data folder after experiment 13's prepare. Writes xreal_shared.csv (fid, group = first | new, age = older | newer LLMs, E = E_minus = the shared passage, s_plus, s_minus)."""
import os, sys, re, difflib, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); X13 = os.path.join(HERE, "..", "13_source_dependent_sentence_verifier"); sys.path.insert(0, X13)
import build_evidence_rows as b
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
old = pd.read_csv("real_pairs_articles.csv").assign(source="first", group="older")
real = pd.read_csv(ROOT + "/paper/results/eval/real_error_summaries.csv"); art = dict(zip(real.doc_id.astype(str), real.premise))
new = pd.read_csv("real_new_test.csv").rename(columns={"finding_id": "fid"}).assign(source="new"); new["premise"] = new.doc_id.astype(str).map(art); assert new.premise.notna().all()
d = pd.concat([old[["fid", "doc_id", "source", "group", "s_plus", "s_minus", "premise"]], new[["fid", "doc_id", "source", "group", "s_plus", "s_minus", "premise"]]], ignore_index=True)
def common(a, c):
    A, C = str(a).split(), str(c).split(); return " ".join(w for t, i1, i2, _, _ in difflib.SequenceMatcher(None, A, C, autojunk=False).get_opcodes() if t == "equal" for w in A[i1:i2])
d["query"] = [common(a, c) or a for a, c in zip(d.s_plus, d.s_minus)]
d["E_shared"] = [b.evidence(p, q, b.K) for p, q in zip(d.premise, d["query"])]
d = d.rename(columns={"group": "age"}).assign(group=d.source, E=d.E_shared, E_minus=d.E_shared)
d[["fid", "doc_id", "group", "age", "E", "E_minus", "s_plus", "s_minus"]].to_csv("xreal_shared.csv", index=False)
print("real pairs with shared evidence", len(d), "| by source", d.source.value_counts().to_dict(), "| K", b.K, "| median query words", int(d["query"].str.split().str.len().median()))
