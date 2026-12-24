"""Annotation package for the screened real LLM errors (416 recorded errors in 395 summary sentences) plus control sentences (blind).

    python build_package.py        (needs pandas, numpy, scikit-learn; reads repository files and the git-ignored real_error_summaries.csv)

Each item is ONE sentence of a real LLM summary with its article. Two kinds, not told apart on screen:
  error    a sentence that holds at least one screened recorded error
           (experiments/gpu_queue/13_source_dependent_sentence_verifier/real_test_subsets/filtered.csv, keep_for_annotation)
  control  another sentence of the same summaries with no recorded error, so that an annotator cannot assume that every sentence
           is wrong, and so that a human-measured false-alarm rate exists. OFF by default (the author's decision, 24 Dec 2026);
           CONTROLS=99 python build_package.py adds 99 of them
Nothing shown says which kind an item is, which LLM wrote it, which error was recorded or what any model scored.
Order: tier 1 first (error sentences that three LLM judges all confirmed, or that the sentence verifier flags), then the rest;
controls are spread evenly; random with seed 0 inside a tier, so a rebuild gives the same files.
Writes  items.csv              item_id, doc_id, sentence, summary_before, passage (five retrieved article sentences)
        articles.csv           doc_id, article
        key_DO_NOT_SHARE.csv   kind, finding ids, LLM, family label, tier, judge votes, verifier scores
"""
import difflib, json, os, random, re, sys
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "experiments", "gpu_queue", "common")); from sentences import split_sentences, scored_sentences
EV = os.path.join(REPO, "paper", "results", "eval")
# e-mail addresses and phone numbers printed in the articles are not kept
clean = lambda x: re.sub(r"(?<!\d)(?:\+972[- ]?|0)(?:5\d|[2-489]|7\d)[- ]?\d{3}[- ]?\d{4}(?!\d)|(?<!\d)1[- ]?[78]00[- ]?\d{2,3}[- ]?\d{3,4}(?!\d)|\*\d{4}(?!\d)", "[phone]",
                         re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "[email]", " ".join(str(x).split())))
norm = lambda s: " ".join(str(s).replace('"', "").replace("״", "").split())
def sim(a, b):
    a, b = norm(a), norm(b)
    if a in b or b in a: return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b)).size / max(1, min(len(a), len(b)))
_c = {}
def passage(article, query, k=5):
    if article not in _c:
        s = [x for x in split_sentences(article) if len(x.split()) >= 3] or [str(article)]
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(s); _c[article] = (s, v, v.transform(s))
    s, v, m = _c[article]; top = sorted(np.argsort(-(m @ v.transform([query]).T).toarray().ravel())[:k])
    return " […] ".join(s[i] for i in top)

F = pd.DataFrame(json.load(open(os.path.join(EV, "all_models_all_findings_master.json")))["findings"]).set_index("finding_id")
real = pd.read_csv(os.path.join(EV, "real_error_summaries.csv")); real["doc_id"] = real.doc_id.astype(str)
K = pd.read_csv(os.path.join(REPO, "experiments", "gpu_queue", "13_source_dependent_sentence_verifier", "real_test_subsets", "filtered.csv"))
K = K[K.keep_for_annotation & K.summary_row.notna()]
err = {}                                                   # (summary row, sentence index) -> the recorded errors in that sentence
for r in K.itertuples():
    row = int(r.summary_row); sents = scored_sentences(real.summary.iloc[row]); j = int(np.argmax([sim(s, F.false_claim[r.finding_id]) for s in sents]))
    err.setdefault((row, j), []).append(r)
rnd = random.Random(0); items = []
for (row, j), rs in err.items():
    tier = 1 if any(x.n_judges_yes == 3 or x.kept_unjudged_metric_flag is True or str(x.kept_unjudged_metric_flag) == "True" for x in rs) else 2
    items.append(dict(kind="error", row=row, j=j, tier=tier, rs=rs))
pool = [(row, j) for row in sorted({k[0] for k in err}) for j in range(len(scored_sentences(real.summary.iloc[row]))) if (row, j) not in err]
N_CONTROLS = int(os.environ.get("CONTROLS", "0"))       # 24 Dec: the author asked to leave the control sentences out for now; CONTROLS=99 puts them back
rnd.shuffle(pool); controls = [dict(kind="control", row=row, j=j, tier=0, rs=[]) for row, j in pool[:N_CONTROLS]]
t1 = [x for x in items if x["tier"] == 1]; t2 = [x for x in items if x["tier"] == 2]; rnd.shuffle(t1); rnd.shuffle(t2)
order = t1 + t2; step = len(order) / max(1, len(controls))
for n, c in enumerate(controls): order.insert(min(len(order), int(round((n + 0.5) * step)) + n), c)     # controls spread evenly
rows, key, arts = [], [], {}
for n, x in enumerate(order, 1):
    r = real.iloc[x["row"]]; sents = scored_sentences(r.summary); s = sents[x["j"]]; iid = f"R{n:03d}"; art = clean(r.premise); arts[r.doc_id] = art
    before = clean(r.summary)[:max(0, clean(r.summary).find(clean(s)[:25]))][-600:]
    rows.append(dict(item_id=iid, doc_id=r.doc_id, sentence=clean(s), summary_before=before, passage=clean(passage(r.premise, s))))
    rs = x["rs"]
    key.append(dict(item_id=iid, kind=x["kind"], tier=x["tier"], finding_ids=" ".join(str(q.finding_id) for q in rs), llm=r.model if r.group == "newer" else " / ".join(sorted({F.model[q.finding_id] for q in rs})),
                    group=r.group, family_llm=" / ".join(sorted({str(q.family_llm) for q in rs})), judges_yes=max([q.n_judges_yes for q in rs], default=""),
                    verifier_flags=any(bool(q.flag_new) for q in rs) if rs else "", p_supported_new=min([q.p_supported_new for q in rs], default="")))
d = pd.DataFrame(rows); k = pd.DataFrame(key); assert d.item_id.is_unique and len(d) == len(k)
d.to_csv(os.path.join(HERE, "items.csv"), index=False, encoding="utf-8-sig"); k.to_csv(os.path.join(HERE, "key_DO_NOT_SHARE.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(sorted(arts.items()), columns=["doc_id", "article"]).to_csv(os.path.join(HERE, "articles.csv"), index=False, encoding="utf-8-sig")
print(f"items {len(d)}: error sentences {int((k.kind == 'error').sum())} (tier 1: {int((k.tier == 1).sum())}, tier 2: {int((k.tier == 2).sum())}), controls {int((k.kind == 'control').sum())}; "
      f"recorded errors covered {sum(len(x['rs']) for x in order)}; articles {len(arts)}")
first = k.head(int((k.tier == 1).sum() * (1.25 if N_CONTROLS else 1))); print(f"first {len(first)} items: tier 1 {int((first.tier == 1).sum())}, controls {int((first.kind == 'control').sum())}, tier 2 {int((first.tier == 2).sum())}")
print("words: sentence median", int(d.sentence.str.split().str.len().median()), "| passage median", int(d.passage.str.split().str.len().median()))
