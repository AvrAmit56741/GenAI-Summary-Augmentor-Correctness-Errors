"""Agreement and results for the 88 real error/correction pairs, once two annotators have finished.

    python compute_agreement.py [answers_A.csv answers_B.csv]
With no arguments it takes the two files in ./answers (answers_<code>.csv, written by the web page) or, when there are
none, sheet_annotator_A.csv and sheet_annotator_B.csv (filled in a spreadsheet; the same answer codes, see README).
Writes agreement_results.txt and validated_pairs.csv (one row per item, both annotators, with the key).
"""
import glob, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["sentence_1_supported", "sentence_2_supported", "meaning_differs", "difference_type", "confidence"]
files = sys.argv[1:3] or sorted(glob.glob(os.path.join(HERE, "answers", "answers_*.csv")))[:2] or [os.path.join(HERE, f"sheet_annotator_{a}.csv") for a in "AB"]
assert len(files) == 2, "two answer files are needed"
key = pd.read_csv(os.path.join(HERE, "key_DO_NOT_SHARE.csv"), encoding="utf-8-sig", dtype=str).set_index("item_id")
def load(f):
    d = pd.read_csv(f, encoding="utf-8-sig", dtype=str).fillna("").set_index("item_id")[FIELDS]
    return d.apply(lambda c: c.str.strip().str.lower())
A, B = load(files[0]), load(files[1]); out = [f"annotator A: {os.path.basename(files[0])}", f"annotator B: {os.path.basename(files[1])}", ""]
done = [i for i in key.index if i in A.index and i in B.index and (A.loc[i] != "").all() and (B.loc[i] != "").all()]
out.append(f"items answered in full by both: {len(done)} of {len(key)}"); assert done, "no item was completed by both annotators"
A, B, K = A.loc[done], B.loc[done], key.loc[done]
def kap(x, y): return float("nan") if len(set(x) | set(y)) < 2 else cohen_kappa_score(x, y)
# per sentence: was it judged supported?
sa = np.r_[A.sentence_1_supported.values, A.sentence_2_supported.values]; sb = np.r_[B.sentence_1_supported.values, B.sentence_2_supported.values]
out += ["", f"sentence supported / not supported / cannot tell ({len(sa)} sentences): raw agreement {np.mean(sa == sb):.3f} | Cohen's kappa {kap(sa, sb):.3f}",
        f"  share 'cannot tell': A {np.mean(sa == 'cannot_tell'):.3f}, B {np.mean(sb == 'cannot_tell'):.3f}",
        f"meaning differs: raw agreement {np.mean(A.meaning_differs.values == B.meaning_differs.values):.3f} | kappa {kap(A.meaning_differs.values, B.meaning_differs.values):.3f}",
        f"difference type: raw agreement {np.mean(A.difference_type.values == B.difference_type.values):.3f} | kappa {kap(A.difference_type.values, B.difference_type.values):.3f}"]
# against the key: the LLM's sentence should be 'not_supported' and its correction 'supported'
def views(D):
    e1 = (K.erroneous_sentence == "1").values
    err = np.where(e1, D.sentence_1_supported.values, D.sentence_2_supported.values); cor = np.where(e1, D.sentence_2_supported.values, D.sentence_1_supported.values)
    return err, cor
(ea, ca), (eb, cb) = views(A), views(B)
res = pd.DataFrame(dict(item_id=done, finding_id=K.finding_id.values, model=K.model.values, family=K.family.values, fold=K.fold.values,
                        A_erroneous=ea, A_correction=ca, B_erroneous=eb, B_correction=cb, A_difference=A.difference_type.values, B_difference=B.difference_type.values))
res["error_confirmed_by_both"] = (ea == "not_supported") & (eb == "not_supported"); res["correction_valid_by_both"] = (ca == "supported") & (cb == "supported")
res["pair_valid_by_both"] = res.error_confirmed_by_both & res.correction_valid_by_both
res["pair_valid_by_at_least_one"] = ((ea == "not_supported") & (ca == "supported")) | ((eb == "not_supported") & (cb == "supported"))
res["grammatical_by_both"] = (A.difference_type.values == "grammatical") & (B.difference_type.values == "grammatical")
n = len(res); pct = lambda x: f"{int(np.sum(x))}/{n} ({100 * np.mean(x):.1f}%)"
out += ["", "Against the key (the annotators did not see it):",
        f"  LLM sentence judged not supported:   A {pct(ea == 'not_supported')}, B {pct(eb == 'not_supported')}, both {pct(res.error_confirmed_by_both)}",
        f"  correction judged supported:         A {pct(ca == 'supported')}, B {pct(cb == 'supported')}, both {pct(res.correction_valid_by_both)}",
        f"  pair valid (error not supported AND correction supported): A {pct((ea == 'not_supported') & (ca == 'supported'))}, B {pct((eb == 'not_supported') & (cb == 'supported'))}, both {pct(res.pair_valid_by_both)}, at least one {pct(res.pair_valid_by_at_least_one)}",
        f"  agreement on 'pair valid': kappa {kap((ea == 'not_supported') & (ca == 'supported'), (eb == 'not_supported') & (cb == 'supported')):.3f}",
        f"  both judged the LLM sentence supported (not an error): {pct((ea == 'supported') & (eb == 'supported'))}",
        f"  difference judged grammatical by both: {pct(res.grammatical_by_both)}", "", "Pair valid by both, per model:"]
out += [f"  {m}: {int(g.pair_valid_by_both.sum())}/{len(g)}" for m, g in res.groupby("model")] + ["", "Pair valid by both, per recorded family (3 items or more):"]
out += [f"  {m}: {int(g.pair_valid_by_both.sum())}/{len(g)}; judged grammatical by both {int(g.grammatical_by_both.sum())}" for m, g in res.groupby("family") if len(g) >= 3]
dis = res[(res.A_erroneous != res.B_erroneous) | (res.A_correction != res.B_correction)]
out += ["", f"items where the annotators disagree on a sentence: {len(dis)}: " + ", ".join(dis.item_id)]
res.to_csv(os.path.join(HERE, "validated_pairs.csv"), index=False, encoding="utf-8-sig"); open(os.path.join(HERE, "agreement_results.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
