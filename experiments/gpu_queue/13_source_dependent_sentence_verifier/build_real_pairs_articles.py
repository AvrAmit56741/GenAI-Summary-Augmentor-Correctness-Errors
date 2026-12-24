"""The real pairs with their full articles, for retrieval_variants.py (other retrieval on the real pairs). Run in the data folder after build_evidence_rows.py."""
import os, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
e = pd.read_csv("evq_real_pairs.csv"); p = pd.read_csv(ROOT + "/thesisdatasets/finetune_datasets/8_real_error_pairs/real_pairs.csv")[["finding_id", "premise"]].rename(columns={"finding_id": "fid"})
m = e[["fid", "doc_id", "fold", "family", "s_plus", "s_minus"]].merge(p, on="fid", how="left"); assert m.premise.notna().all() and len(m) == len(e)
m.to_csv("real_pairs_articles.csv", index=False); print("real pairs with articles", len(m), "| articles", m.premise.nunique())
