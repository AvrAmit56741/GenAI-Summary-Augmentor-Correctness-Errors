"""Four-row items made from REAL errors. For a real pair whose corrected words stand in the evidence, the edited evidence E'
is the evidence with each corrected span (up to four words) replaced by the erroneous one, so that E' states what the erroneous sentence says:
(E, corrected) and (E', erroneous) are supported, (E, erroneous) and (E', corrected) are not. This is the two-sources test on
real LLM errors, not on injected ones. Run in the data folder after build_evidence_rows.py. Writes real_four_row_test.csv."""
import re, difflib, pandas as pd
import os
d = pd.read_csv("evq_real_pairs.csv").assign(source="first")
if os.path.exists("real_new_test.csv"):      # the second real pairs (all 15 LLMs), built by build_real_new_test.py before this script
    n_ = pd.read_csv("real_new_test.csv").rename(columns={"finding_id": "fid"}).assign(fold=-1, source="new"); d = pd.concat([d, n_[["fid", "doc_id", "fold", "family", "E", "s_plus", "s_minus", "source"]]], ignore_index=True)
W = lambda t: re.findall(r"\w+", str(t)); rows = []
def inside(x, t): return re.search(rf"(?<!\w){re.escape(x)}(?!\w)", t)
for r in d.itertuples():
    a, b = W(r.s_plus), W(r.s_minus); E = str(r.E); Ecf = E; n = 0; ok = True
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal": continue
        if tag != "replace" or i2 - i1 > 4 or j2 - j1 > 4: ok = False; break      # only replaced spans of up to four words: nothing added or dropped
        x, y = " ".join(a[i1:i2]), " ".join(b[j1:j2])
        if not inside(x, Ecf) or inside(y, E): ok = False; break                  # the corrected span stands in the evidence and the erroneous one does not
        Ecf = re.sub(rf"(?<!\w){re.escape(x)}(?!\w)", y, Ecf); n += 1
    if ok and n: rows.append(dict(fid=r.fid, doc_id=r.doc_id, fold=r.fold, family=r.family, E=E, E_cf=Ecf, s_plus=r.s_plus, s_minus=r.s_minus, n_spans=n, source=r.source))
o = pd.DataFrame(rows); o.to_csv("real_four_row_test.csv", index=False); print("real four-row items", len(o), "of", len(d), "real pairs | articles", o.doc_id.nunique(), "| one replaced span", int((o.n_spans == 1).sum()), "| by source", o.source.value_counts().to_dict())
