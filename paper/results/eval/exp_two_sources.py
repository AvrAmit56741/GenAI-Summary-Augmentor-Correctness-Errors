"""Same summary, two sources (reviewer request): does the binary verifier check the summary against the article?

For a one-word edit (faithful word g -> injected word c) from layers_words_sample.csv, in an article where g occurs
as a whole word and c does not occur at all, build
    article A = original article            article B = A with every whole-word g replaced by c
    summary S_g = faithful reference         summary S_c = reference with g -> c at the edited position
S_g is supported by A and contradicted by B; S_c is supported by B and contradicted by A. The summaries are
identical across the two sources, so a classifier that judges the summary alone scores both sources the same.
No LLM is used. Limits: B is edited by string replacement and may be ungrammatical for inflected words, and other
occurrences of g in A may be unrelated to the summary's claim.

    ~/.cache/morphevalheb_env/bin/python3 exp_two_sources.py  -> two_sources.jsonl / two_sources_summary.csv / .txt

For a retrained verifier set VERIFIER_MODEL=<model dir> and VERIFIER_TAG=<name>; outputs then get the suffix _<name>.
"""
import json, os, re, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
OUT = os.path.join(HERE, f"two_sources{R.verifier_suffix()}.jsonl")
strip = lambda t: re.sub(r"^[^\w]+|[^\w]+$", "", t)
w = pd.read_csv(os.path.join(HERE, "layers_words_sample.csv")).drop_duplicates("unit_id")
b = R.load_bench(); m = b[b.part == "MAFAT-Aug"]
g = m[(m.y == 1) & m.method.isna()].drop_duplicates("doc_id").set_index("doc_id")
items = []
for r in w.itertuples():
    if r.doc_id not in g.index: continue
    art, gold = g.premise[r.doc_id], g.hypothesis[r.doc_id]; gw, cw = strip(str(r.gold_word)), strip(str(r.corr_word))
    if len(gw) < 2 or len(cw) < 2 or gw == cw or gold.count(r.gold_sent) != 1: continue
    pat_g = re.compile(r"(?<![\w])" + re.escape(gw) + r"(?![\w])"); pat_c = re.compile(r"(?<![\w])" + re.escape(cw) + r"(?![\w])")
    n = len(pat_g.findall(art))
    if n == 0 or pat_c.search(art): continue                      # g must be in the article, c must not
    if len(pat_g.findall(r.gold_sent)) != 1: continue             # the faithful word must be unique in its sentence
    s_c = gold.replace(r.gold_sent, pat_g.sub(lambda _: cw, r.gold_sent, count=1), 1)
    items.append(dict(unit_id=int(r.unit_id), doc=str(r.doc_id), kind=r.kind, gold_word=gw, corr_word=cw, n_replaced=n,
                      A=art, B=pat_g.sub(lambda _: cw, art), S_g=gold, S_c=s_c))
print("usable units", len(items), "| articles", len({i["doc"] for i in items}), pd.Series([i["kind"] for i in items]).value_counts().to_dict(), flush=True)
done = {json.loads(l)["unit_id"] for l in open(OUT)} if os.path.exists(OUT) else set()
tok, model = R.load_verifier(); cache = {}
def p(a, s):
    k = (hash(a), s)
    if k not in cache:
        enc = tok(a, s, return_tensors="pt", truncation="only_first", max_length=int(os.environ.get("EVAL_MAXLEN", 3072))).to(R.device())
        with torch.no_grad(): cache[k] = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
    return cache[k]
with open(OUT, "a") as fh:
    for i, it in enumerate(items):
        if it["unit_id"] in done: continue
        row = {k: v for k, v in it.items() if k not in ("A", "B", "S_g", "S_c")}
        row.update(A_Sg=p(it["A"], it["S_g"]), B_Sg=p(it["B"], it["S_g"]), A_Sc=p(it["A"], it["S_c"]), B_Sc=p(it["B"], it["S_c"]))
        fh.write(json.dumps(row, ensure_ascii=False) + "\n"); fh.flush()
        if (i + 1) % 50 == 0: print(f"  {i + 1}/{len(items)}", flush=True)
d = pd.DataFrame([json.loads(l) for l in open(OUT)]).drop_duplicates("unit_id")
def rep(x, name):
    y = np.r_[np.ones(2 * len(x)), np.zeros(2 * len(x))]; s = np.r_[x.A_Sg, x.B_Sc, x.B_Sg, x.A_Sc]
    return dict(set=name, n=len(x), articles=x.doc.nunique(),
                same_summary_right_source_higher=float(np.mean(np.r_[x.A_Sg > x.B_Sg, x.B_Sc > x.A_Sc])),
                same_summary_score_moves_over_0_01=float(np.mean(np.r_[abs(x.A_Sg - x.B_Sg) > 0.01, abs(x.B_Sc - x.A_Sc) > 0.01])),
                auc_supported_vs_contradicted=float(roc_auc_score(y, s)),
                accepted_supported=float(np.mean(np.r_[x.A_Sg, x.B_Sc] >= 0.5)), accepted_contradicted=float(np.mean(np.r_[x.B_Sg, x.A_Sc] >= 0.5)),
                same_source_gold_summary_higher=float(np.mean(x.A_Sg > x.A_Sc)))
rows = [rep(d, "all")] + [rep(x, k) for k, x in d.groupby("kind") if len(x) >= 15]
s = pd.DataFrame(rows); s.to_csv(os.path.join(HERE, f"two_sources_summary{R.verifier_suffix()}.csv"), index=False)
txt = s.round(3).to_string(index=False); open(os.path.join(HERE, f"two_sources{R.verifier_suffix()}.txt"), "w").write(txt + "\n"); print(txt)
