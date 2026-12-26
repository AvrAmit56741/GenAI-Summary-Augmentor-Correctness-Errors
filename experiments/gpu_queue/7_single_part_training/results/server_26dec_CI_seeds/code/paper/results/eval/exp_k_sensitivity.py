"""K-sensitivity of the binary verifier (reviewer request): recall as a function of the number K of one-word edits.

Edits are the aligned (faithful word -> injected word) pairs of layers_words_sample.csv (1,004 units, 164 MAFAT
articles), taken from the benchmark's own injected negatives. Each edit is applied alone to the faithful reference
summary: the faithful word (which must occur exactly once in its sentence) is replaced by the injected word, nothing
else changes.
For each article the edits are shuffled once (seed 0) and applied cumulatively, so the K-edit summary contains the
(K-1)-edit summary's edits plus one. K = 1, 2, 3, 5, 7, 9. Every single edit is also scored alone (per-kind recall).
Threshold: 5th percentile of the scores of the unedited references (5% false alarms); 0.5 is reported too.

    ~/.cache/morphevalheb_env/bin/python3 exp_k_sensitivity.py   -> k_sensitivity.jsonl / _summary.csv / _by_kind.csv / .txt

For a retrained verifier set VERIFIER_MODEL=<model dir> and VERIFIER_TAG=<name>; outputs then get the suffix _<name>.
"""
import json, os, random, re, sys
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_eval as R
KS = [1, 2, 3, 5, 7, 9]; OUT = os.path.join(HERE, f"k_sensitivity{R.verifier_suffix()}.jsonl")
strip = lambda t: re.sub(r"^[^\w]+|[^\w]+$", "", t)
w = pd.read_csv(os.path.join(HERE, "layers_words_sample.csv")).drop_duplicates("unit_id")
b = R.load_bench(); m = b[b.part == "MAFAT-Aug"]
g = m[(m.y == 1) & m.method.isna()].drop_duplicates("doc_id").set_index("doc_id")          # original references only
neg = m[m.y == 0].sample(frac=1, random_state=0).drop_duplicates("doc_id").set_index("doc_id")
def wpat(x):
    return re.compile(r"(?<![\w])" + re.escape(x) + r"(?![\w])")
def apply(summ, edits):
    """edits: list of (gold_sent, gi, gold_word, corr_word). The faithful word must occur exactly once, as a whole
    word, in its sentence (gi comes from another tokenizer and is not used). Returns None if any edit does not fit."""
    by = {}
    for gs, gi, gw, cw in edits: by.setdefault(gs, []).append((strip(str(gw)), strip(str(cw))))
    for gs, es in by.items():
        if summ.count(gs) != 1: return None
        t = gs
        for gw, cw in es:
            if len(gw) < 2 or not cw or gw == cw or len(wpat(gw).findall(t)) != 1: return None
            t = wpat(gw).sub(lambda _: cw, t, count=1)
        summ = summ.replace(gs, t, 1)
    return summ
jobs = []
for doc, u in w.groupby("doc_id", sort=False):
    if doc not in g.index: continue
    art, gold = g.premise[doc], g.hypothesis[doc]
    es = [(r.gold_sent, int(r.gi), r.gold_word, r.corr_word, int(r.unit_id), r.kind) for r in u.itertuples()]
    es = [e for e in es if apply(gold, [e[:4]]) is not None]
    seen, uniq = set(), []
    for e in es:                                                    # one edit per faithful word
        if (e[0], strip(str(e[2]))) not in seen: seen.add((e[0], strip(str(e[2])))); uniq.append(e)
    if not uniq: continue
    random.Random(0).shuffle(uniq)
    jobs.append(dict(doc=doc, art=art, text=gold, version="gold", k=0, n_units=len(uniq)))
    if doc in neg.index: jobs.append(dict(doc=doc, art=art, text=neg.hypothesis[doc], version="multi", k=-1, n_units=len(uniq)))
    for e in uniq: jobs.append(dict(doc=doc, art=art, text=apply(gold, [e[:4]]), version="single", k=1, unit_id=e[4], kind=e[5], n_units=len(uniq)))
    for k in KS:
        if len(uniq) >= k:
            t = apply(gold, [e[:4] for e in uniq[:k]])
            if t is not None: jobs.append(dict(doc=doc, art=art, text=t, version=f"k{k}", k=k, kinds=[e[5] for e in uniq[:k]], n_units=len(uniq)))
print("articles", len({j["doc"] for j in jobs}), "| jobs", len(jobs), {v: sum(j["version"] == v for j in jobs) for v in ["gold", "multi", "single"] + [f"k{k}" for k in KS]}, flush=True)
done = {}
if os.path.exists(OUT):
    for l in open(OUT): j = json.loads(l); done[(j["doc"], j["version"], j.get("unit_id", -1))] = j
tok, model = R.load_verifier(); cache = {}
with open(OUT, "a") as fh:
    for i, j in enumerate(jobs):
        key = (j["doc"], j["version"], j.get("unit_id", -1))
        if key in done: continue
        ck = (j["art"][:300], j["text"])
        if ck not in cache:
            enc = tok(j["art"], j["text"], return_tensors="pt", truncation="only_first", max_length=int(os.environ.get("EVAL_MAXLEN", 3072))).to(R.device())
            with torch.no_grad(): cache[ck] = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
        r = {k: v for k, v in j.items() if k not in ("art", "text")}; r["p"] = cache[ck]; r["words"] = len(j["text"].split())
        fh.write(json.dumps(r, ensure_ascii=False) + "\n"); fh.flush(); done[key] = r
        if (i + 1) % 100 == 0: print(f"  {i + 1}/{len(jobs)}", flush=True)
d = pd.DataFrame(done.values()); gold = d[d.version == "gold"]; gold = gold[gold.p >= 0.5]      # references the verifier accepts
if len(gold): d = d[d.doc.isin(gold.doc)]; thr = float(np.quantile(gold.p, 0.05))
else: thr = float("nan"); print("no unedited reference scored >= 0.5: the 5%-false-alarm threshold is undefined, flagged_5fa = NaN", flush=True)
def wil(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n); return (c - h, c + h)
full = set(d[d.n_units >= 9].doc); rows = []
for name, sel in [("all articles", d), ("articles with 9+ edits", d[d.doc.isin(full)])]:
    for v in ["gold", "single"] + [f"k{k}" for k in KS] + ["multi"]:
        x = sel[sel.version == v]
        if not len(x): continue
        f5, f50 = int((x.p < thr).sum()), int((x.p < 0.5).sum()); lo, hi = wil(f5, len(x)) if thr == thr else (np.nan, np.nan)
        rows.append(dict(set=name, version=v, n=len(x), articles=x.doc.nunique(), flagged_5fa=f5 / len(x) if thr == thr else np.nan, ci_lo=lo, ci_hi=hi, flagged_05=f50 / len(x), median_p=x.p.median()))
s = pd.DataFrame(rows); s.to_csv(os.path.join(HERE, f"k_sensitivity_summary{R.verifier_suffix()}.csv"), index=False)
x = d[d.version == "single"]; bk = x.groupby("kind").apply(lambda q: pd.Series(dict(n=len(q), flagged_5fa=(q.p < thr).mean() if thr == thr else np.nan, flagged_05=(q.p < 0.5).mean()))).reset_index().sort_values("flagged_5fa", ascending=False)
bk.to_csv(os.path.join(HERE, f"k_sensitivity_by_kind{R.verifier_suffix()}.csv"), index=False)
txt = f"threshold (5% false alarms on {len(gold)} accepted references): P(faithful) < {thr:.4f}\n\n" + s.round(3).to_string(index=False) + "\n\nsingle edits by kind\n" + bk.round(3).to_string(index=False) + "\n"
open(os.path.join(HERE, f"k_sensitivity{R.verifier_suffix()}.txt"), "w").write(txt); print(txt)
