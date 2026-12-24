"""Corrections to filtered.csv after reading the removed errors (24 Dec). Removal must be sure, so every doubtful removal is undone.
1. not_located: 23 of the 116 are in fact found (similarity >= 0.6, not_located_recheck.csv); 22 of them sit in a sentence that already
   carries another recorded error (the sentence test keeps one error id per sentence). They are kept, with that sentence's scores.
2. all_three_judges_no_error: 5 of the 18 are returned. 155 and 226: the error is an attribution across sentences, the judges saw a
   sentence that is fine on its own. 55 (binyan change), 140 (generalisation), 148 (numbers): arguable, left to the annotators.
3. foreign: 371 is returned; the foreign word is beside the recorded error, not the error itself.
    python apply_manual_recheck.py   -> filtered.csv rewritten (column recheck_note added)"""
import os, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, "filtered.csv")); R = pd.read_csv(os.path.join(HERE, "not_located_recheck.csv"))
d["recheck_note"] = ""; ix = d.set_index("finding_id").index
score_cols = ["summary_row", "p_supported_new", "p_supported_released", "p_unfaithful_summary_released", "flag_new", "flag_released_sentence", "flag_released_summary"]
for r in R[R.best_sim >= 0.6].itertuples():
    i = d.index[d.finding_id == r.finding_id][0]; d.loc[i, ["removed", "located", "recheck_note"]] = ["", True, "found on recheck"]
    if pd.notna(r.shares_sentence_with):
        j = d.index[d.finding_id == int(r.shares_sentence_with)][0]
        d.loc[i, score_cols] = d.loc[j, score_cols].values; d.loc[i, "recheck_note"] = f"same sentence as finding {int(r.shares_sentence_with)}"
for fid, why in {155: "error is across sentences", 226: "error is across sentences", 55: "arguable", 140: "arguable", 148: "arguable", 371: "foreign word is beside the error"}.items():
    i = d.index[d.finding_id == fid][0]; d.loc[i, ["removed", "recheck_note"]] = ["", "returned after reading: " + why]
d["removed"] = d.removed.fillna(""); d["keep_for_annotation"] = d.removed == ""
d.to_csv(os.path.join(HERE, "filtered.csv"), index=False)
print("kept", int(d.keep_for_annotation.sum()), "| removed", int((~d.keep_for_annotation).sum())); print(d.removed.replace("", "KEPT").value_counts().to_string())
k = d[d.keep_for_annotation]; print("kept by group", k.group.value_counts().to_dict(), "| models", k.model.nunique(), "| distinct sentences", k.dropna(subset=["summary_row"]).drop_duplicates(["summary_row", "p_supported_new"]).shape[0])
