"""MorphDense pilot (round-4 triage, experiment 2): does detection depend on HOW a fact is encoded, and do
metrics react to grammaticality instead of factuality?

Templated, fully controlled items. Each item is a short Hebrew source introducing two people (X = the true referent,
Y = the distractor) and one-sentence claims that differ in exactly one property.

Family P (possessive encoding) -- the same wrong fact ("it was Y's, not X's") expressed four ways:
    entity     ... את ההצעה של יואב          named entity
    pronoun    ... את ההצעה שלו              free possessive pronoun
    suffix     ... את הצעתו                  bound possessive suffix
    redundant  ... את הצעתו של יואב          suffix + named entity
  each with its faithful twin (X instead of Y). pronoun/suffix exist only for opposite-gender pairs (the gender of
  the form is what identifies the referent); same-gender pairs are an entity/redundant control.
  + `clash`: suffix gender contradicts the name (הצעתו של דנה) -- ungrammatical, referent still named.

Family V (verb agreement, 2x2 grammaticality x factuality):
    gram+faithful  X + verb in X's gender        ungram+faithful   X + verb in the other gender
    gram+unfaith   Y + verb in Y's gender        ungram+unfaith    Y + verb in the other gender

Main statistic: paired accuracy = P(score(faithful) > score(unfaithful twin)), ties 0.5, bootstrap over items.

    python exp_morphdense.py build     -> morphdense_items.jsonl
    python exp_morphdense.py local     -> cache/morphdense_scores.jsonl   (MorphEvalHeb, HEntailment, HebNLI, FactCG, SummaC-ZS)
    python exp_morphdense.py llm       -> same cache                      (zero-shot YES/NO judges via OpenRouter)
    python exp_morphdense.py analyze   -> morphdense_summary.csv, morphdense_cells.csv
"""
import itertools
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
ITEMS = os.path.join(HERE, "morphdense_items.jsonl")
CACHE = os.path.join(HERE, "cache", "morphdense_scores.jsonl")
JUDGES = ["openai/gpt-5.4-mini", "anthropic/claude-haiku-4.5", "google/gemini-2.5-flash"]

MALE = ["יואב", "עומר", "איתי", "רון", "גיא", "אורי", "יוסי", "משה"]
FEMALE = ["דנה", "מיכל", "נועה", "שירה", "תמר", "יעל", "מאיה", "ענת"]

# intro (A, B), subject + verb, definite noun, noun + 3sg.m suffix, noun + 3sg.f suffix
P_FRAMES = [
    ("{A} ו{B} הגישו הצעות לוועדה.", "הוועדה אישרה", "ההצעה", "הצעתו", "הצעתה"),
    ("{A} ו{B} הגישו בקשות לעירייה.", "העירייה דחתה", "הבקשה", "בקשתו", "בקשתה"),
    ("{A} ו{B} הציגו תוכניות להנהלה.", "ההנהלה אימצה", "התוכנית", "תוכניתו", "תוכניתה"),
    ("{A} ו{B} הגישו עבודות למרצה.", "המרצה שיבח", "העבודה", "עבודתו", "עבודתה"),
    ("{A} ו{B} מסרו הצהרות למשטרה.", "המשטרה פרסמה", "ההצהרה", "הצהרתו", "הצהרתה"),
    ("{A} ו{B} הגישו תלונות לנציבות.", "הנציבות בדקה", "התלונה", "תלונתו", "תלונתה"),
    ("{A} ו{B} הגישו עתירות לבית המשפט.", "בית המשפט קיבל", "העתירה", "עתירתו", "עתירתה"),
    ("{A} ו{B} שלחו המלצות לשר.", "השר אימץ", "ההמלצה", "המלצתו", "המלצתה"),
    ("{A} ו{B} מסרו גרסאות לחוקרים.", "החוקרים קיבלו", "הגרסה", "גרסתו", "גרסתה"),
    ("{A} ו{B} שלחו תשובות לעורך.", "העורך פרסם", "התשובה", "תשובתו", "תשובתה"),
]
# intro, (X verb m, f), X tail, (Y verb m, f), Y tail
V_FRAMES = [
    ("{A} ו{B} התמודדו בבחירות לראשות הוועד.", ("ניצח", "ניצחה"), "בבחירות", ("הפסיד", "הפסידה"), ""),
    ("{A} ו{B} עבדו באותה חברה.", ("התפטר", "התפטרה"), "מהחברה", ("נשאר", "נשארה"), "בתפקיד"),
    ("{A} ו{B} נסעו במכונית שהתהפכה.", ("נפצע", "נפצעה"), "בתאונה", ("יצא", "יצאה"), "ללא פגע"),
    ("{A} ו{B} עמדו לדין באותה פרשה.", ("הורשע", "הורשעה"), "בדין", ("זוכה", "זוכתה"), ""),
    ("{A} ו{B} הגישו מועמדות לתפקיד המנהל.", ("נבחר", "נבחרה"), "לתפקיד", ("נדחה", "נדחתה"), ""),
    ("{A} ו{B} עבדו באותו מפעל.", ("פוטר", "פוטרה"), "מהמפעל", ("קודם", "קודמה"), "לתפקיד ניהולי"),
    ("{A} ו{B} השתתפו בתחרות הריצה.", ("זכה", "זכתה"), "במקום הראשון", ("פרש", "פרשה"), "באמצע"),
    ("{A} ו{B} למדו באותה אוניברסיטה.", ("סיים", "סיימה"), "את התואר", ("עזב", "עזבה"), "את הלימודים"),
]


def sp(*parts):
    return " ".join(p for p in parts if p)


def people(rng, gx, gy):
    x = rng.choice(MALE if gx == "m" else FEMALE)
    y = rng.choice([n for n in (MALE if gy == "m" else FEMALE) if n != x])
    return x, y


def build(seed=0):
    rng = random.Random(seed)
    rows, iid = [], 0

    def add(fam, frame, gx, gy, order, src, cond, faithful, gram, claim, x, y):
        rows.append({"item": iid, "family": fam, "frame": frame, "gx": gx, "gy": gy, "x_first": order,
                     "pair": "opposite" if gx != gy else "same", "x": x, "y": y, "source": src,
                     "cond": cond, "faithful": int(faithful), "grammatical": int(gram), "claim": claim})

    for fi, (intro, sv, noun, sm, sf) in enumerate(P_FRAMES):
        for gx, gy, reps in [("m", "f", 3), ("f", "m", 3), ("m", "m", 1), ("f", "f", 1)]:
            for order, _ in itertools.product([1, 0], range(reps)):
                x, y = people(rng, gx, gy)
                a, b = (x, y) if order else (y, x)
                src = sp(intro.format(A=a, B=b), f"{sv} רק את {noun} של {x}.")
                suf = {"m": sm, "f": sf}
                pro = {"m": "שלו", "f": "שלה"}
                for who, g, fa in [(x, gx, 1), (y, gy, 0)]:
                    add("P", fi, gx, gy, order, src, "entity", fa, 1, f"{sv} את {noun} של {who}.", x, y)
                    add("P", fi, gx, gy, order, src, "redundant", fa, 1, f"{sv} את {suf[g]} של {who}.", x, y)
                    if gx != gy:
                        add("P", fi, gx, gy, order, src, "pronoun", fa, 1, f"{sv} את {noun} {pro[g]}.", x, y)
                        add("P", fi, gx, gy, order, src, "suffix", fa, 1, f"{sv} את {suf[g]}.", x, y)
                        other = "f" if g == "m" else "m"
                        add("P", fi, gx, gy, order, src, "clash", fa, 0, f"{sv} את {suf[other]} של {who}.", x, y)
                iid += 1
    for fi, (intro, vx, tx, vy, ty) in enumerate(V_FRAMES):
        for gx, gy in [("m", "f"), ("f", "m"), ("m", "m"), ("f", "f")]:
            for order, _ in itertools.product([1, 0], range(2)):
                x, y = people(rng, gx, gy)
                a, b = (x, y) if order else (y, x)
                k = {"m": 0, "f": 1}
                src = sp(intro.format(A=a, B=b), sp(x, vx[k[gx]], tx), "ו" + sp(y, vy[k[gy]], ty) + ".")
                for who, g, fa in [(x, gx, 1), (y, gy, 0)]:
                    add("V", fi, gx, gy, order, src, "verb", fa, 1, sp(who, vx[k[g]], tx) + ".", x, y)
                    add("V", fi, gx, gy, order, src, "verb", fa, 0, sp(who, vx[1 - k[g]], tx) + ".", x, y)
                iid += 1
    d = pd.DataFrame(rows)
    d["cid"] = np.arange(len(d))
    d.to_json(ITEMS, orient="records", lines=True, force_ascii=False)
    print("items", d.item.nunique(), "claims", len(d))
    print(d.groupby(["family", "pair", "cond", "grammatical", "faithful"]).size().unstack().to_string())
    for _, r in d[d.item.isin([0, 60, d.item.max()])].iterrows():
        print(r["family"], r.cond, "F" if r.faithful else "U", "g" if r.grammatical else "*", "|", r.source, "||", r.claim)


def load_items():
    return pd.read_json(ITEMS, lines=True)


def cached():
    c = {}
    if os.path.exists(CACHE):
        for j in map(json.loads, open(CACHE)):
            c[(j["metric"], j["cid"])] = j["v"]
    return c


def put(metric, cid, v):
    with open(CACHE, "a") as fh:
        fh.write(json.dumps({"metric": metric, "cid": int(cid), "v": v}) + "\n")


def local(bs=32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import run_eval as R
    d = load_items()
    c = cached()
    specs = [("MorphEvalHeb", os.path.join(R.MODELS, "NLI-hebrew-binary-correctness-metric"), lambda p: p[:, 1]),
             ("HEntailment", "ronke21/HEntailment-neodictabert", lambda p: p[:, 0]),
             ("HebNLI", "ronke21/hebnli-neodictabert", lambda p: p[:, 0])]
    for name, path, pick in specs:
        todo = d[[(name, i) not in c for i in d.cid]]
        if todo.empty:
            continue
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True,
                                                                   torch_dtype=torch.float32).to(R.device()).eval()
        for i in range(0, len(todo), bs):
            b = todo.iloc[i:i + bs]
            enc = tok(list(b.source), list(b.claim), return_tensors="pt", padding=True, truncation=True,
                      max_length=512).to(R.device())
            with torch.no_grad():
                p = pick(torch.softmax(model(**enc).logits.float(), -1)).cpu().numpy()
            for cid, v in zip(b.cid, p):
                put(name, cid, float(v))
        print(name, "done", len(todo), flush=True)
        del model
    try:
        from exp_multisource import Scorers
        f = None
        for name in ["FactCG", "SummaC-ZS"]:
            todo = d[[(name, i) not in c for i in d.cid]]
            for k, r in enumerate(todo.itertuples()):
                f = f or Scorers()
                put(name, r.cid, f(name, r.source, r.claim))
                if k % 300 == 0:
                    print(name, k, len(todo), flush=True)
    except Exception as e:  # noqa: BLE001
        print("FactCG/SummaC skipped:", repr(e)[:300])


PROMPT = ("You check factual consistency of Hebrew text.\n\nSource:\n{src}\n\nClaim:\n{claim}\n\n"
          "Is the claim fully supported by the source? Judge only the facts, not style or grammar. "
          "Answer with exactly one word: YES or NO.")


def llm(models=None, workers=8):
    from concurrent.futures import ThreadPoolExecutor
    import exp_finesure as fs
    key = fs.get_key()
    d = load_items()
    for model in (models or JUDGES):
        c = cached()
        todo = d[[(model, i) not in c for i in d.cid]]
        if todo.empty:
            continue
        try:
            first = fs._call_one(key, model, PROMPT.format(src=todo.iloc[0].source, claim=todo.iloc[0].claim), max_tokens=20)
        except Exception as e:  # noqa: BLE001
            print("SKIP", model, repr(e)[:200], flush=True)
            continue
        print(model, "first reply:", first[:40], "| todo", len(todo), flush=True)

        def one(r):
            raw = fs._call_one(key, model, PROMPT.format(src=r.source, claim=r.claim), max_tokens=20).upper()
            return r.cid, (1.0 if "YES" in raw and "NO" not in raw.replace("NOT", "") else 0.0 if "NO" in raw else np.nan)
        t0 = time.time()
        with ThreadPoolExecutor(workers) as ex:
            for k, (cid, v) in enumerate(ex.map(one, [r for r in todo.itertuples()])):
                if not np.isnan(v):
                    put(model, cid, v)
                if k % 300 == 0:
                    print(f"  {model} {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def paired(f, u, rng, n=2000):
    """f, u: arrays of scores for faithful / unfaithful twins (same items). Returns acc, lo, hi."""
    s = np.where(f > u, 1.0, np.where(f == u, 0.5, 0.0))
    b = [s[rng.integers(len(s), size=len(s))].mean() for _ in range(n)]
    return s.mean(), *np.percentile(b, [2.5, 97.5])


def analyze():
    d = load_items()
    c = pd.DataFrame([json.loads(x) for x in open(CACHE)]).drop_duplicates(["metric", "cid"], keep="last")
    rng = np.random.default_rng(0)
    out, cells = [], []
    for metric, g in c.groupby("metric"):
        m = d.merge(g[["cid", "v"]], on="cid")
        # --- Family P: paired accuracy per encoding (grammatical claims only), opposite- and same-gender pairs
        p = m[(m.family == "P")]
        for pair in ["opposite", "same"]:
            for cond in ["entity", "pronoun", "suffix", "redundant", "clash"]:
                q = p[(p.pair == pair) & (p.cond == cond)]
                w = q.pivot_table(index="item", columns="faithful", values="v").dropna()
                if len(w) < 10:
                    continue
                acc, lo, hi = paired(w[1].to_numpy(), w[0].to_numpy(), rng)
                out.append({"metric": metric, "family": "P", "pair": pair, "contrast": cond, "n": len(w),
                            "paired_acc": acc, "ci_lo": lo, "ci_hi": hi,
                            "mean_faithful": w[1].mean(), "mean_unfaithful": w[0].mean()})
        # --- Family V: 2x2 cell means + factual effect and grammar effect
        v = m[m.family == "V"]
        for (gr, fa), q in v.groupby(["grammatical", "faithful"]):
            cells.append({"metric": metric, "grammatical": gr, "faithful": fa, "n": len(q), "mean_score": q.v.mean(),
                          "accepted": (q.v >= .5).mean()})
        w = v.pivot_table(index="item", columns=["grammatical", "faithful"], values="v").dropna()
        for name, a, b in [("factual effect (grammatical claims)", (1, 1), (1, 0)),
                           ("factual effect (ungrammatical claims)", (0, 1), (0, 0)),
                           ("grammar effect (faithful claims)", (1, 1), (0, 1)),
                           ("grammar effect (unfaithful claims)", (1, 0), (0, 0))]:
            acc, lo, hi = paired(w[a].to_numpy(), w[b].to_numpy(), rng)
            out.append({"metric": metric, "family": "V", "pair": "all", "contrast": name, "n": len(w),
                        "paired_acc": acc, "ci_lo": lo, "ci_hi": hi, "mean_faithful": w[a].mean(), "mean_unfaithful": w[b].mean()})
    t = pd.DataFrame(out)
    t.to_csv(os.path.join(HERE, "morphdense_summary.csv"), index=False)
    pd.DataFrame(cells).to_csv(os.path.join(HERE, "morphdense_cells.csv"), index=False)
    pd.set_option("display.width", 250)
    P = t[t.family == "P"]
    print("Family P, paired accuracy (faithful scored above unfaithful twin), opposite-gender pairs")
    print(P[P.pair == "opposite"].pivot(index="metric", columns="contrast", values="paired_acc")[
        ["entity", "pronoun", "suffix", "redundant", "clash"]].round(3).to_string())
    print("\nFamily P, same-gender control")
    print(P[P.pair == "same"].pivot(index="metric", columns="contrast", values="paired_acc").round(3).to_string())
    print("\nFamily V, paired contrasts (first cell scored above second)")
    print(t[t.family == "V"].pivot(index="metric", columns="contrast", values="paired_acc").round(3).to_string())
    print("\nFamily V, share accepted (score >= 0.5) per cell")
    cc = pd.DataFrame(cells)
    cc["cell"] = np.where(cc.grammatical == 1, "gram", "UNGRAM") + "+" + np.where(cc.faithful == 1, "faithful", "UNFAITHFUL")
    print(cc.pivot(index="metric", columns="cell", values="accepted").round(3).to_string())


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "llm":
        llm(sys.argv[2:] or None)
    else:
        {"build": build, "local": local, "analyze": analyze}[cmd]()
