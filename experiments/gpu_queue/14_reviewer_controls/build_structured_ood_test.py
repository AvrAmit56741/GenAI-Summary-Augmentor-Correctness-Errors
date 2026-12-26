"""Structured out-of-distribution test: evidence and claims are generated from a structured fact (relation, A, B), so the label follows
from the relation and not from an edit. The claim states the fact with the CONVERSE relation (A beat B  <->  B lost to A), which no
training item does: four-row items edit a word, and the control items of experiment 13 keep the verb.
For a fact r(A, B):  E states r(A, B), E_cf states r(B, A);  s_plus = converse(B, A) is supported by E only, s_minus = converse(A, B) by E_cf only.
Both sentences hold the same words, so word overlap cannot rank them. Kinds (held-out constructions):
  converse          E is one plain sentence
  embedded          E reports the fact inside a subordinate clause
  lexical_conflict  E holds a second fact about B and a third person with the forward verb; s_minus uses that verb and shares more words with E
  combined          embedded + lexical_conflict
Run in the data folder. Writes xtest_structured_ood.csv (id, kind, relation, E, E_cf, s_plus, s_minus), scored by train.py and the baselines."""
import itertools, re, os, pandas as pd
F = ["תמר", "נועה", "שירה", "הדס"]; M = ["גלעד", "רועי", "עומר", "איתי"]; G = {**{n: 1 for n in F}, **{n: 0 for n in M}}
# relation: (forward verb m/f, forward pattern, converse verb m/f, converse pattern); {v} verb, {a} subject, {b} other person
R = dict(
  win=(("ניצח", "ניצחה"), "{a} {v} את {b} בגמר", ("הפסיד", "הפסידה"), "{a} {v} ל{b} בגמר"),
  rent=(("השכיר", "השכירה"), "{a} {v} את הדירה ל{b}", ("שכר", "שכרה"), "{a} {v} את הדירה מ{b}"),
  teach=(("לימד", "לימדה"), "{a} {v} את {b} נגינה", ("למד", "למדה"), "{a} {v} נגינה אצל {b}"),
  lend=(("הלווה", "הלוותה"), "{a} {v} כסף ל{b}", ("לווה", "לוותה"), "{a} {v} כסף מ{b}"),
  order=(("נכנס", "נכנסה"), "{a} {v} לאולם לפני {b}", ("נכנס", "נכנסה"), "{a} {v} לאולם אחרי {b}"),
  employ=(("העסיק", "העסיקה"), "{a} {v} את {b} במשרד", ("עבד", "עבדה"), "{a} {v} במשרד אצל {b}"),
  hand=(("מסר", "מסרה"), "{a} {v} חבילה ל{b}", ("לקח", "לקחה"), "{a} {v} חבילה מ{b}"),
  age=(("מבוגר", "מבוגרת"), "{a} {v} מ{b} בשנתיים", ("צעיר", "צעירה"), "{a} {v} מ{b} בשנתיים"))
fwd = lambda r, a, b: R[r][1].format(a=a, b=b, v=R[r][0][G[a]]); conv = lambda r, a, b: R[r][3].format(a=a, b=b, v=R[r][2][G[a]])
emb = lambda t: "בעיתון נכתב כי " + t
people = F + M; rows = []
for r in R:
    for i, (a, b) in enumerate(itertools.permutations(people, 2)):
        if i % 9 != (list(R).index(r) % 9): continue                      # 6 ordered pairs a relation, mixed genders
        c = next(x for x in people if x not in (a, b) and G[x] != G[b]) if True else None
        sp, sm = conv(r, b, a), conv(r, a, b)                              # B <converse> A: true under r(A, B)
        rows.append(("converse", r, fwd(r, a, b) + ".", fwd(r, b, a) + ".", sp + ".", sm + "."))
        rows.append(("embedded", r, emb(fwd(r, a, b)) + ".", emb(fwd(r, b, a)) + ".", sp + ".", sm + "."))
        e2, e2cf = f"{fwd(r, a, b)}. בנוסף, {fwd(r, b, c)}.", f"{fwd(r, b, a)}. בנוסף, {fwd(r, a, c)}."
        rows.append(("lexical_conflict", r, e2, e2cf, sp + ".", fwd(r, b, a) + "."))   # the unsupported sentence repeats the forward verb that E uses for B
        rows.append(("combined", r, f"{emb(fwd(r, a, b))}. בנוסף, {fwd(r, b, c)}.", f"{emb(fwd(r, b, a))}. בנוסף, {fwd(r, a, c)}.", sp + ".", fwd(r, b, a) + "."))
o = pd.DataFrame(rows, columns=["kind", "relation", "E", "E_cf", "s_plus", "s_minus"]); o.insert(0, "id", range(len(o)))
W = lambda t: set(re.findall(r"[\u0590-\u05ff]+", str(t))); ov = lambda e, s: len(W(s) & W(e)) / len(W(s))
o["overlap_favours"] = [("plus" if ov(e, p) > ov(e, m) else "minus" if ov(e, p) < ov(e, m) else "tie") for e, p, m in zip(o.E, o.s_plus, o.s_minus)]
assert not (o.overlap_favours == "plus").any(), "word overlap must never favour the supported sentence"
assert (o.s_plus != o.s_minus).all() and (o.E != o.E_cf).all() and not o.duplicated(["E", "s_plus", "s_minus"]).any()
for f in ("evq_train_robust.csv", "evq_train.csv"):      # no training item may hold a verb of this test
    if os.path.exists(f):
        tr = pd.read_csv(f, usecols=["E", "s_plus", "s_minus", "family"]); sw = tr[tr.family.astype(str).str.startswith("same_words_")]
        verbs = {v for x in R.values() for v in x[0] + x[2]}; tw = {w for c in ("E", "s_plus", "s_minus") for t in sw[c] for w in W(t)}
        print(f, "| control items", len(sw), "| test verbs also in the control items:", sorted(verbs & tw), "| test names also there:", sorted(set(people) & tw)); assert not (verbs & tw) and not (set(people) & tw), "the test shares verbs or names with the control training items"; break
o.to_csv("xtest_structured_ood.csv", index=False)
print("structured OOD items", len(o), "| by kind", o.kind.value_counts().to_dict(), "| relations", o.relation.nunique(), "| word overlap favours", o.overlap_favours.value_counts().to_dict())
