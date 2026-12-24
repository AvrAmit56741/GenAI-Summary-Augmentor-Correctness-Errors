"""Two candidate real-error test subsets, built from all 525 recorded errors (15 LLMs), with no "3 words" limit.

Subset 1 (candidates): the erroneous sentence is located in a stored summary AND an LLM labeler put the error in one of the
                       25 declared families. Both conditions are provisional: annotators must confirm that the sentence is
                       really unsupported and that the family is right.
Subset 2             : subset 1 AND the source-dependent sentence verifier flags the erroneous sentence (P(supported) < 0.5).
                       It is selected by the metric's own output, so detection on it is 100% by construction; it serves to
                       describe what the metric catches, not to measure how often it catches.

Inputs  paper/results/eval/all_models_all_findings_master.json, real_error_summaries.csv, severity.csv,
        family_gap_real_labels.jsonl (GPT-5.4-mini labels of the finder rows; exp_family_gap.py), thesisdatasets/error_finder/*.csv
        results/real_sentence_test_scores.csv of this experiment (sentence scores: released verifier, new verifier seed 42)
Output  subsets.csv (one row per recorded error) and a printed summary.      python build_subsets.py
"""
import glob, json, os, re, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "../../../.."))
EV = os.path.join(ROOT, "paper/results/eval")
sys.path.insert(0, EV)
from exp_family_gap import FAMILIES, load_rows
norm = lambda s: re.sub(r"\s+", " ", re.sub(r"[*_#`\"״]", "", str(s))).strip()

F = pd.DataFrame(json.load(open(os.path.join(EV, "all_models_all_findings_master.json")))["findings"])
F["article_id"] = F.article_id.astype(str)
real = pd.read_csv(os.path.join(EV, "real_error_summaries.csv")); real["doc_id"] = real.doc_id.astype(str)

# 1. family of each error, from the existing LLM labels of the finder rows (matched on article and quoted erroneous text)
rows = load_rows(); lab = pd.read_json(os.path.join(EV, "family_gap_real_labels.jsonl"), lines=True).set_index("row_id").family
rows["family"] = rows.row_id.map(lab); rows["doc_id"] = rows.doc_id.astype(str); rows["ev"] = rows.evidence_from_summary.map(norm)
by_doc = {k: g for k, g in rows.groupby("doc_id")}
def family(f):
    g = by_doc.get(f.article_id); fc = norm(f.false_claim)
    if g is None: return ""
    hit = g[g.ev.map(lambda e: bool(e) and (e in fc or fc in e))]
    return str(hit.family.iloc[0]) if len(hit) and isinstance(hit.family.iloc[0], str) else ""
F["family_llm"] = [family(f) for f in F.itertuples()]
extra = os.path.join(HERE, "family_labels_extra.jsonl")      # label_missing_families.py: the errors the first labelling did not cover
if os.path.exists(extra):
    ex = pd.read_json(extra, lines=True).drop_duplicates("finding_id").set_index("finding_id").family
    F["family_llm"] = [ex.get(i, "") if not v else v for i, v in zip(F.finding_id, F.family_llm)]
F["in_declared_family"] = F.family_llm.isin([k for k in FAMILIES if k != "other"])

# 2. location of the erroneous sentence and the two sentence scores
S = pd.read_csv(os.path.join(HERE, "..", "results", "real_sentence_test_scores.csv"))
S = S[S.y == 1].drop_duplicates("finding_id").set_index("finding_id")
F["located"] = F.finding_id.isin(S.index)
for c in ("sid", "released", "new"): F[{"sid": "summary_row", "released": "p_supported_released", "new": "p_supported_new"}[c]] = F.finding_id.map(S[c])
F["flag_new"] = F.p_supported_new < 0.5; F["flag_released_sentence"] = F.p_supported_released < 0.5

# 3. whole-summary score of the released verifier (older five models: severity.csv)
sev = pd.read_csv(os.path.join(EV, "severity.csv"), usecols=["doc_id", "generative_summary", "unfaithful_prob"])
sev = {(str(r.doc_id), norm(r.generative_summary)): r.unfaithful_prob for r in sev.itertuples()}
real["p_unfaithful_summary"] = [sev.get((r.doc_id, norm(r.summary))) for r in real.itertuples()]
F["p_unfaithful_summary_released"] = F.summary_row.map(lambda i: real.p_unfaithful_summary.iloc[int(i)] if pd.notna(i) else None)
F["flag_released_summary"] = F.p_unfaithful_summary_released > 0.5
F["group"] = F.run_tier.map(lambda t: "older" if t == "historical_pool" else "newer")

F["subset1_candidate"] = F.located & F.in_declared_family
F["subset2"] = F.subset1_candidate & F.flag_new
cols = ["finding_id", "group", "model", "article_id", "family_llm", "in_declared_family", "located", "summary_row", "p_supported_new", "p_supported_released",
        "p_unfaithful_summary_released", "flag_new", "flag_released_sentence", "flag_released_summary", "subset1_candidate", "subset2"]
F[cols].to_csv(os.path.join(HERE, "subsets.csv"), index=False)

pct = lambda x: f"{100 * x.mean():.0f}%"
print("recorded errors", len(F), "| family labelled", int((F.family_llm != "").sum()), "| in a declared family", int(F.in_declared_family.sum()), "| located", int(F.located.sum()))
s1 = F[F.subset1_candidate]; s2 = F[F.subset2]
print("SUBSET 1 candidates", len(s1), "| older", int((s1.group == "older").sum()), "newer", int((s1.group == "newer").sum()), "| models", s1.model.nunique())
print("  flagged: new sentence verifier", pct(s1.flag_new), "| released verifier on the sentence", pct(s1.flag_released_sentence),
      "| released verifier on the whole summary", pct(s1.flag_released_summary[s1.p_unfaithful_summary_released.notna()]), f"(n={int(s1.p_unfaithful_summary_released.notna().sum())})")
print("SUBSET 2", len(s2), "| older", int((s2.group == "older").sum()), "newer", int((s2.group == "newer").sum()), "| models", s2.model.nunique())
t = s1.groupby("family_llm").agg(n=("flag_new", "size"), flagged_new=("flag_new", "sum")).sort_values("n", ascending=False); t["rate"] = (100 * t.flagged_new / t.n).round(0)
print(t.to_string())
out = F[F.located & ~F.in_declared_family]; print("located, not in a declared family (other or unlabelled)", len(out), "| flagged by the new verifier", pct(out.flag_new))
