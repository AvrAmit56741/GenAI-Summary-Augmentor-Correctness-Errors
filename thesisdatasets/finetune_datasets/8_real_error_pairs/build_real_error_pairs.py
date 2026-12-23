"""Dataset 8: real LLM errors with their minimal corrections, as full-summary pairs, with folds by article.

    python build_real_error_pairs.py        (needs pandas; reads only repository files)

Sources
  paper/results/eval/posttrain_audit/items.json   94 (erroneous sentence, corrected sentence) items of five LLMs; the 6
                                                  with verdict REJECT are dropped -> 88
  paper/results/eval/real_error_summaries.csv     the 333 real erroneous summaries (built by build_real_error_summaries.py)
  paper/results/eval/severity.csv                 number of recorded errors of each older-model summary
Writes
  real_pairs.csv   one row per item: premise, hypothesis = the LLM summary with the error, original_hypothesis = the
                   same summary with that one sentence replaced by its correction, fold, clean_original (True when
                   the summary has no other recorded error, so the corrected summary can be called faithful),
                   n_errors_in_summary, model, family, edit, finding_id, doc_id
  real_folds.csv   doc_id, fold (0-4) for every article of the 333 real erroneous summaries (207 article ids)
  build_report.txt
Folds are by article: all summaries and pairs of one article are in the same fold. Texts are whitespace-normalised.
"""
import hashlib, json, os
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); EV = os.path.join(HERE, "..", "..", "..", "paper", "results", "eval")
norm = lambda x: " ".join(str(x).split()); K = 5
h = lambda s: hashlib.md5(str(s).encode()).hexdigest()
real = pd.read_csv(os.path.join(EV, "real_error_summaries.csv")); real["ns"] = real.summary.map(norm); real["na"] = real.premise.map(norm)
sev = pd.read_csv(os.path.join(EV, "severity.csv")); n_err = dict(zip(sev.generative_summary.map(norm), sev.n_errors))
items = [x for x in json.load(open(os.path.join(EV, "posttrain_audit", "items.json"))) if x["verdict"] != "REJECT"]
rows, rep = [], []
for x in items:
    e, c = norm(x["err_sentence"]), norm(x["correct_sentence"]); m = real[real.ns.str.contains(e, regex=False)]
    assert len(m) == 1, f"finding {x['finding_id']}: erroneous sentence found in {len(m)} stored summaries"
    m = m.iloc[0]; assert norm(x["article"]) == m.na and e != c and m.ns in n_err
    rows.append(dict(finding_id=x["finding_id"], doc_id=str(m.doc_id), model=x["model"], family=x["family"], edit=x["edit"], premise=m.na, hypothesis=m.ns,
                     original_hypothesis=m.ns.replace(e, c), n_errors_in_summary=int(n_err[m.ns]), clean_original=int(n_err[m.ns]) == 1))
d = pd.DataFrame(rows); assert (d.hypothesis != d.original_hypothesis).all() and not d.duplicated(["premise", "hypothesis", "original_hypothesis"]).any()
# Folds by article id (two ids come with two slightly different stored texts; grouping by id keeps both texts of an
# article in one fold). First the articles that have pairs, then the others, each group dealt round-robin in hash order.
real["doc_id"] = real.doc_id.astype(str); assert real.groupby("na").doc_id.nunique().max() == 1, "one article text under two ids"
art = real.drop_duplicates("doc_id")[["doc_id"]].copy(); art["has_pair"] = art.doc_id.isin(set(d.doc_id)); art["k"] = art.doc_id.map(h)
art = art.sort_values(["has_pair", "k"], ascending=[False, True]); fold = {}
for _, g in art.groupby("has_pair", sort=False):
    for i, a in enumerate(g.doc_id): fold[a] = i % K
d["fold"] = d.doc_id.map(fold); real["fold"] = real.doc_id.map(fold)
assert d.groupby("premise").fold.nunique().max() == 1 and real.groupby("na").fold.nunique().max() == 1
d.to_csv(os.path.join(HERE, "real_pairs.csv"), index=False)
real[["doc_id", "fold"]].drop_duplicates().to_csv(os.path.join(HERE, "real_folds.csv"), index=False)
rep += [f"pairs {len(d)}; distinct summaries {d.hypothesis.nunique()}; articles {d.premise.nunique()}; models {d.model.value_counts().to_dict()}",
        f"pairs whose summary has no other recorded error (clean_original) {int(d.clean_original.sum())}; other recorded errors in the summary: {d.n_errors_in_summary.value_counts().sort_index().to_dict()}",
        f"pairs per fold {d.fold.value_counts().sort_index().to_dict()}; clean pairs per fold {d[d.clean_original].fold.value_counts().sort_index().to_dict()}",
        f"real erroneous summaries per fold {real.fold.value_counts().sort_index().to_dict()} on {real.na.nunique()} articles; articles per fold {real.drop_duplicates('na').fold.value_counts().sort_index().to_dict()}",
        f"families {d.family.value_counts().to_dict()}",
        f"changed words per pair (median) {int(pd.Series([len(set(a.split()) ^ set(b.split())) for a, b in zip(d.hypothesis, d.original_hypothesis)]).median())}; summary words median {int(d.hypothesis.str.split().str.len().median())}"]
print("\n".join(rep)); open(os.path.join(HERE, "build_report.txt"), "w").write("Dataset 8 build report\n\n" + "\n".join(rep) + "\n")
