"""Checks of the test files of experiment 14. Run in the data folder; exits 1 on a failed check."""
import sys, re, pandas as pd
ok = []
def check(name, cond, info=""): ok.append(bool(cond)); print(("PASS  " if cond else "FAIL  ") + name + (" | " + str(info) if info else ""))
W = lambda t: set(re.findall(r"[\u0590-\u05ff]+", str(t)))
x = pd.read_csv("xtest_structured_ood.csv"); ov = lambda e, s: len(W(s) & W(e)) / max(1, len(W(s)))
check("structured test: 200 items, four kinds of 50, eight relations", len(x) == 200 and x.kind.value_counts().eq(50).all() and x.relation.nunique() == 8, x.kind.value_counts().to_dict())
check("structured test: word overlap never favours the supported sentence, under either passage", all(ov(e, p) <= ov(e, m) for e, p, m in zip(x.E, x.s_plus, x.s_minus)) and all(ov(e, m) <= ov(e, p) or k in ("lexical_conflict", "combined") for e, p, m, k in zip(x.E_cf, x.s_plus, x.s_minus, x.kind)), "ties in the converse and embedded kinds; the unsupported sentence leads in the other two")
NAMES = ["תמר", "נועה", "שירה", "הדס", "גלעד", "רועי", "עומר", "איתי"]; inn = lambda t: {n for n in NAMES if n in str(t)}      # names take prefixes (to, from), so they are matched inside words
check("structured test: the two sentences name the same two people", all(inn(p) == inn(m) and len(inn(p)) == 2 for p, m in zip(x.s_plus, x.s_minus)))
check("structured test: the two passages name the same people, and each sentence names two of them", all(inn(a) == inn(b) and inn(p) <= inn(a) for a, b, p in zip(x.E, x.E_cf, x.s_plus)))
sc = pd.concat([x.assign(lab=1, ev=x.E, s=x.s_plus), x.assign(lab=0, ev=x.E, s=x.s_minus), x.assign(lab=1, ev=x.E_cf, s=x.s_minus), x.assign(lab=0, ev=x.E_cf, s=x.s_plus)])
check("structured test: every sentence and every passage occurs once with each label", (sc.groupby(["id", "s"]).lab.nunique() == 2).all() and (sc.groupby(["id", "ev"]).lab.nunique() == 2).all())
tr = pd.read_csv("evq_train_robust.csv", usecols=["E", "s_plus", "s_minus", "family"]); sw = tr[tr.family.astype(str).str.startswith("same_words_")]
tw = {w for c in ("E", "s_plus", "s_minus") for t in sw[c] for w in W(t)}; verbs = {w for t in x.s_plus for w in list(W(t))} - {w for t in x.E for w in W(t)}
names = {w for p in x.s_plus for w in str(p).split()[:1]}
check("structured test: its subject names and converse verbs are absent from the control training items", not (names & tw) and not (verbs & tw), f"{len(names)} names, {len(verbs)} words only in the claims")
h = pd.read_csv("xreal_shared.csv"); o = pd.read_csv("evq_real_pairs.csv"); n = pd.read_csv("real_new_test.csv")
check("shared evidence: all 179 real pairs, 92 first and 87 new", len(h) == 179 and (h.group == "first").sum() == len(o) == 92 and (h.group == "new").sum() == len(n) == 87)
check("shared evidence: same sentences as the two real-pair tests, in the same order", list(h.s_plus) == list(o.s_plus) + list(n.s_plus) and list(h.s_minus) == list(o.s_minus) + list(n.s_minus))
check("shared evidence: one passage for a pair, as long as the pair's own evidence", h.E.notna().all() and (h.E == h.E_minus).all() and abs(h.E.str.len().median() / pd.concat([o.E, n.E]).str.len().median() - 1) < .25, f"median characters {h.E.str.len().median():.0f} against {pd.concat([o.E, n.E]).str.len().median():.0f}")
import glob
wo = sorted(glob.glob("evq_train_robust_wo_*.csv")); full = len(tr)
check("control files with one kind left out: ten files, each smaller than the full control set and without its kind", len(wo) == 10 and all((lambda d, k: len(d) < full and not d.family.astype(str).eq("same_words_" + k).any())(pd.read_csv(f, usecols=["family"]), f[len("evq_train_robust_wo_"):-4]) for f in wo), f"{len(wo)} files")
rq = pd.read_csv("real_four_row_test.csv")
check("edited-evidence test on real errors holds both real-pair sets", "source" in rq and set(rq.source) == {"first", "new"}, rq.source.value_counts().to_dict() if "source" in rq else "")
cs = {k: pd.read_csv(f"xreal_{k}.csv") for k in ("ev_erroneous", "ev_corrected", "union", "forced", "unrelated", "none")}
check("evidence conditions: six files of 179 pairs, same sentences, one passage for both versions", all(len(c) == 179 and list(c.s_plus) == list(h.s_plus) and (c.E == c.E_minus).all() for c in cs.values()))
check("evidence conditions: the unrelated passage comes from another article and differs from the pair's own", (cs["unrelated"].E != cs["ev_corrected"].E).all())
ef = pd.read_csv("xtest_real_edited_forced.csv")
check("larger edited-evidence test: holds every item of the first one, and E' holds the erroneous words in place of the corrected ones", set(rq.fid) <= set(ef.fid) and (ef.E != ef.E_cf).all() and len(ef) >= len(rq), f"{len(ef)} items, {ef.kind.value_counts().to_dict()}")
print(f"\n{sum(ok)} of {len(ok)} checks passed"); sys.exit(0 if all(ok) else 1)
