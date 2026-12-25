"""Second real-pair test: the 87 pairs of real_pairs_new.csv (errors of all 15 LLMs that had no minimal correction; 42 from the newer LLMs).
Corrections written by one LLM and accepted by two blinded LLM judges (extend_real_pairs.py). Evidence as for the first real pairs:
E retrieved with the corrected sentence, E_minus with the erroneous one. Run in the data folder after build_evidence_rows.py. Writes real_new_test.csv."""
import os, pandas as pd, build_evidence_rows as b
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
real = pd.read_csv(ROOT + "/paper/results/eval/real_error_summaries.csv"); art = dict(zip(real.doc_id.astype(str), real.premise))
d = pd.read_csv(HERE + "/real_pairs_new.csv"); d["premise"] = d.doc_id.astype(str).map(art); assert d.premise.notna().all()
d = d.assign(E=[b.evidence(a, s, b.K) for a, s in zip(d.premise, d.s_plus)], E_minus=[b.evidence(a, s, b.K) for a, s in zip(d.premise, d.s_minus)])
d[["finding_id", "doc_id", "group", "model", "family", "s_plus", "s_minus", "E", "E_minus"]].to_csv("real_new_test.csv", index=False); print("new real pairs", len(d), "| by group", d.group.value_counts().to_dict(), "| articles", d.doc_id.nunique())
