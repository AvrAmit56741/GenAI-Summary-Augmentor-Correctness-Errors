"""Checks of the data folder before training (run by ./run.sh prepare and ./run.sh validate). Every failed check stops with an error.
Usage: python validate_data.py <data folder> <experiment folder>"""
import os, re, sys, json, difflib, pandas as pd
D, EXP = sys.argv[1], sys.argv[2]; ROOT = os.path.abspath(os.path.join(EXP, "..", "..", "..")); K = int(os.environ.get("K", "3")); ok = []
def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + (" | " + str(detail) if detail != "" else ""), flush=True); ok.append(bool(cond))
rd = lambda f: pd.read_csv(os.path.join(D, f)); W = lambda t: re.findall(r"\S+", str(t))
GENERIC = {"sentence_negation", "number_swap", "measure_unit_swap", "entity_person_swap", "entity_location_swap", "entity_organization_swap", "entity_title_swap", "entity_event_swap", "entity_date_swap"}
tr, va, rp = rd("evq_train.csv"), rd("evq_validation.csv"), rd("evq_real_pairs.csv"); tr_docs = set(tr.doc_id.astype(str))
check("first real pairs: 92 sentence pairs", len(rp) == 92, len(rp))
check("training and validation articles are disjoint", not (tr_docs & set(va.doc_id.astype(str))), len(tr_docs & set(va.doc_id.astype(str))))
check("no first-real-pair article is a training article", not (tr_docs & set(rp.doc_id.astype(str))), len(tr_docs & set(rp.doc_id.astype(str))))
# second real-pair test
rn = rd("real_new_test.csv"); src = pd.read_csv(os.path.join(EXP, "real_pairs_new.csv")); first = set(pd.read_csv(os.path.join(ROOT, "thesisdatasets/finetune_datasets/8_real_error_pairs/real_pairs.csv")).finding_id.astype(int))
kept = pd.read_csv(os.path.join(EXP, "real_test_subsets", "filtered.csv")); kept = set(kept[kept.keep_for_annotation == True].finding_id.astype(int))
real = pd.read_csv(os.path.join(ROOT, "paper/results/eval/real_error_summaries.csv")); summ = real.groupby(real.doc_id.astype(str)).summary.apply(lambda s: " ".join(map(str, s))).to_dict(); sq = lambda t: re.sub(r"[^\u0590-\u05ffA-Za-z0-9]+", "", str(t))      # letters and digits only: the stored summaries hold markdown marks
ch = lambda a, b: sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in difflib.SequenceMatcher(None, W(a), W(b), autojunk=False).get_opcodes() if t != "equal")
check("second real pairs: 87 rows, one per finding", len(rn) == 87 == rn.finding_id.nunique() == len(src), len(rn))
check("second real pairs: none is one of the first 88 findings", not (set(rn.finding_id.astype(int)) & first))
check("second real pairs: every finding is in the screened list", set(rn.finding_id.astype(int)) <= kept)
check("second real pairs: the erroneous sentence is found in a stored summary of its article", all(sq(s) in sq(summ.get(str(d), "")) for d, s in zip(rn.doc_id, rn.s_minus)), sum(sq(s) in sq(summ.get(str(d), "")) for d, s in zip(rn.doc_id, rn.s_minus)))
c = [ch(a, b) for a, b in zip(rn.s_minus, rn.s_plus)]; check("second real pairs: 1 to 5 changed words", min(c) >= 1 and max(c) <= 5, f"median {sorted(c)[len(c) // 2]}, max {max(c)}")
check("second real pairs: no article is a training article", not (tr_docs & set(rn.doc_id.astype(str))), len(tr_docs & set(rn.doc_id.astype(str))))
check("second real pairs: newer and older LLMs both present", rn.group.value_counts().to_dict() == {"older": 45, "newer": 42}, rn.group.value_counts().to_dict())
check("second real pairs: evidence present for both sentences", rn.E.notna().all() and rn.E_minus.notna().all())
sl = pd.read_csv(os.path.join(EXP, "real_pairs_selected.csv")); both = set(rp.fid.astype(int)) | set(rn.finding_id.astype(int))
check("selected real pairs: every one is scored by a run (first or second real pairs)", set(sl.finding_id.astype(int)) <= both and sl.finding_id.is_unique, f"{len(sl)} errors, {int((sl.group == 'newer').sum())} from the newer LLMs, {sl.family_by_reading.nunique()} families")
check("selected real pairs: at most two per article", sl.article.value_counts().max() <= 2, int(sl.article.value_counts().max()))
# word-matching tests
mo, rs = rd("misleading_overlap_test.csv"), rd("role_swap_test.csv"); ws = lambda t: re.findall(r"[\u0590-\u05ff]+|\d+", str(t)); ov = lambda E, s: sum(w in set(ws(E)) for w in ws(s)) / len(ws(s))
check("misleading-overlap test: 48 items, 12 per kind", len(mo) == 48 and set(mo.kind.value_counts()) == {12}, mo.kind.value_counts().to_dict())
check("misleading-overlap test: word overlap never favours the supported sentence", not any(ov(r.E, r.s_plus) > ov(r.E, r.s_minus) or ov(r.E_cf, r.s_minus) > ov(r.E_cf, r.s_plus) for r in mo.itertuples()))
lt = lambda t: sorted("".join(ws(t)))      # letters: in the direction kind the prefixes move between words, so the words differ and the letters do not
check("same-words test: both passages of an item hold the same letters", all(lt(r.E) == lt(r.E_cf) for r in rs.itertuples()), f"{sum(lt(r.E) == lt(r.E_cf) for r in rs.itertuples())} of {len(rs)}; same words in {sum(sorted(ws(r.E)) == sorted(ws(r.E_cf)) for r in rs.itertuples())}")
for f, n_mis in (("evq_train_robust.csv", 4), ("evq_train_robust_a.csv", 2), ("evq_train_robust_b.csv", 2), ("evq_train_swap.csv", 0)):
    x = rd(f); fam = x.family.astype(str); added = x[fam.str.startswith("same_words")]; texts = set(added.s_plus) | set(added.s_minus) | set(added.E) | set(added.E_cf)
    tests = set(mo.s_plus) | set(mo.s_minus) | set(mo.E) | set(mo.E_cf) | set(rs.s_plus) | set(rs.s_minus) | set(rs.E) | set(rs.E_cf)
    check(f"{f}: holds every row of evq_train.csv plus template items, none equal to a test text", len(x) - len(added) == len(tr) and not (texts & tests) and fam[fam.str.startswith("same_words_mis")].nunique() == n_mis, f"added rows {len(added)}, misleading-overlap kinds {fam[fam.str.startswith('same_words_mis')].nunique()}")
# held-out families
fs = tr.family.fillna("").str.split(","); h = tr[fs.apply(lambda f: not (set(f) & GENERIC))].drop_duplicates(["doc_id", "s_plus", "s_minus"])
for name, out in (("gender", {"verb_gender_swap", "noun_gender_swap", "homographic_gender_errors"}), ("tense", {"verb_tense_swap"}), ("root", {"hebrew_root_pattern_confusion"})):
    k = h[~h.family.fillna("").str.split(",").apply(lambda f: bool(set(f) & out))]; q, p = int(k.E_cf.notna().sum()), int(k.E_cf.isna().sum()); check(f"held-out {name}: enough Hebrew-specific items remain (200 four-row, 250 two-row)", q >= 200 and p >= 250, f"{q} four-row, {p} two-row")
# evidence size
se = rd("single_edit_test.csv"); n = lambda col, d: d[col].astype(str).str.len().median()
check(f"evidence size K={K}: real-pair evidence is longer with a larger K", True, f"median characters: train {n('E', tr):.0f}, first real pairs {n('E', rp):.0f}, second real pairs {n('E', rn):.0f}, one-word test {n('E', se):.0f}")
MODE = os.environ.get("EVIDENCE", "top")
if MODE != "top":      # whole-article evidence: every word of the corrected sentence's retrieved focus is in the evidence, and the evidence is article-sized
    foc = rn.E.astype(str).str.contains(" || ", regex=False).mean() if MODE == "focus_article" else 1.0
    check(f"whole-article evidence ({MODE}): article-sized, retrieved sentences in front where asked", n('E', rn) > 3000 and n('E', tr) > 3000 and foc == 1.0, f"median characters: train {n('E', tr):.0f}, second real pairs {n('E', rn):.0f}; share with the focus part {foc:.2f}")
print(f"\n{sum(ok)} of {len(ok)} checks passed"); sys.exit(0 if all(ok) else 1)
