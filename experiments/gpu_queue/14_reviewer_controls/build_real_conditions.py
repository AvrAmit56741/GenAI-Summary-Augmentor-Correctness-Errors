"""The real pairs under other evidence conditions, and a larger edited-evidence test on real errors.
Run in the data folder after build_real_shared_test.py. Both versions of a pair read the SAME passage in every xreal file:
  xreal_ev_erroneous.csv   the evidence retrieved by the erroneous sentence
  xreal_ev_corrected.csv   the evidence retrieved by the corrected sentence
  xreal_union.csv          the union of the two (article order)
  xreal_forced.csv         the corrected sentence's evidence, with the article sentences that hold the corrected words forced in
  xreal_unrelated.csv      the evidence of a pair from another article (control: no relevant source)
  xreal_none.csv           no evidence (control)
xtest_real_edited_forced.csv: the edited-evidence test of experiment 13 (real_four_row_test.csv) on every real pair whose corrected
words stand anywhere in the ARTICLE: the sentences that hold them are forced into the evidence, then replaced to give E'.
kind = retrieved (the corrected words were already in the retrieved evidence) | forced."""
import os, sys, re, difflib, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "13_source_dependent_sentence_verifier"))
import build_evidence_rows as b
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..")); K = b.K
old = pd.read_csv("real_pairs_articles.csv").assign(group="first"); real = pd.read_csv(ROOT + "/paper/results/eval/real_error_summaries.csv"); art = dict(zip(real.doc_id.astype(str), real.premise))
new = pd.read_csv("real_new_test.csv").rename(columns={"finding_id": "fid"}).assign(group="new"); new["premise"] = new.doc_id.astype(str).map(art)
d = pd.concat([old[["fid", "doc_id", "group", "family", "s_plus", "s_minus", "premise"]], new[["fid", "doc_id", "group", "family", "s_plus", "s_minus", "premise"]]], ignore_index=True)
W = lambda t: re.findall(r"\w+", str(t)); inside = lambda x, t: re.search(rf"(?<!\w){re.escape(x)}(?!\w)", str(t))
def top(article, query, k=K): s, v, m = b.art(article); sim = (m @ v.transform([query]).T).toarray().ravel(); return list(np.argsort(-sim)[:k]), s
def spans(sp, sm):      # replaced spans of up to four words; None when something was added or dropped
    a, c = W(sp), W(sm); out = []
    for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, c, autojunk=False).get_opcodes():
        if t == "equal": continue
        if t != "replace" or i2 - i1 > 4 or j2 - j1 > 4: return None
        out.append((" ".join(a[i1:i2]), " ".join(c[j1:j2])))
    return out or None
cond = {k: [] for k in ("ev_erroneous", "ev_corrected", "union", "forced")}; edited = []
for r in d.itertuples():
    ic, s = top(r.premise, r.s_plus); ie, _ = top(r.premise, r.s_minus); join = lambda idx: " ".join(s[i] for i in sorted(idx))
    sp = spans(r.s_plus, r.s_minus); need = []
    if sp:
        for x, _y in sp: need += [next((i for i in list(ic) + list(range(len(s))) if inside(x, s[i])), None)]      # the best-ranked sentence that holds the corrected span
    forced = [i for i in dict.fromkeys(need) if i is not None]; fi = forced + [i for i in ic if i not in forced][:max(0, K - len(forced))]
    cond["ev_erroneous"].append(join(ie)); cond["ev_corrected"].append(join(ic)); cond["union"].append(join(set(ic) | set(ie))); cond["forced"].append(join(fi))
    if sp and None not in need:
        E = join(fi); Ecf = E; ok = True
        for x, y in sp:
            if not inside(x, Ecf) or inside(y, E): ok = False; break
            Ecf = re.sub(rf"(?<!\w){re.escape(x)}(?!\w)", y, Ecf)
        if ok: edited.append(dict(fid=r.fid, doc_id=r.doc_id, source=r.group, family=r.family, kind="retrieved" if all(i in ic for i in forced) else "forced", E=E, E_cf=Ecf, s_plus=r.s_plus, s_minus=r.s_minus, n_spans=len(sp)))
base = d[["fid", "doc_id", "group", "s_plus", "s_minus"]]
for k, v in cond.items(): base.assign(E=v, E_minus=v).to_csv(f"xreal_{k}.csv", index=False)
docs = d.doc_id.astype(str).values; other = [next(j for j in list(range(i + 1, len(d))) + list(range(i)) if docs[j] != docs[i]) for i in range(len(d))]
un = [cond["ev_corrected"][j] for j in other]; base.assign(E=un, E_minus=un).to_csv("xreal_unrelated.csv", index=False); base.assign(E="-", E_minus="-").to_csv("xreal_none.csv", index=False)
e = pd.DataFrame(edited); e.insert(0, "id", range(len(e))); e.to_csv("xtest_real_edited_forced.csv", index=False)
print("real pairs", len(d), "| evidence conditions:", ", ".join(list(cond) + ["unrelated", "none"]), "| pairs where forcing changed the evidence", int(sum(a != c for a, c in zip(cond["forced"], cond["ev_corrected"]))))
print("edited-evidence items on real errors:", len(e), "| kind", e.kind.value_counts().to_dict(), "| source", e.source.value_counts().to_dict(), "| articles", e.doc_id.nunique(), "| families", e.family.nunique())
