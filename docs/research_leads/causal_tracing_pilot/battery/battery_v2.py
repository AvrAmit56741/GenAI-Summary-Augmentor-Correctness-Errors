"""Root-cause battery v2 (PREREGISTRATION.md, "v2 amendment"). Errors + matched control positions, on the model that
made each error.

    ~/.cache/morphevalheb_env/bin/python3 battery_v2.py [--limit N] [--masks 48] [--cmasks 32] [--controls 2]
                                                         [--samples 20] [--out results_v2_dictalm2.jsonl]
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from sklearn.linear_model import LassoCV

from battery import CATALOG_NAME, DEV, ITEMS, MODEL_ID, Scorer, classify, ngrams  # same model, prompt and scoring

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v2_dictalm2.jsonl")
HEB_WORD = re.compile(r"[א-ת][א-ת\"'״׳-]*")


def spans(text):
    """Sentence spans (start, end) over the ORIGINAL string; text between spans (separators) is never removed."""
    out, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if m.start() > start:
            out.append((start, m.start()))
        start = m.end()
    if start < len(text):
        out.append((start, len(text)))
    return out


def ablate(text, sp, keep):
    """Remove the spans whose keep flag is False; all True returns `text` unchanged."""
    parts, pos = [], 0
    for (a, b), k in zip(sp, keep):
        parts.append(text[pos:a])
        if k:
            parts.append(text[a:b])
        pos = b
    parts.append(text[pos:])
    return "".join(parts)


def words(text):
    return {w.strip(".,:;\"'()״׳-") for w in text.split()}


def diff_words(a, b):
    A, B = set(a.split()), set(b.split())
    strip = lambda w: w.strip(".,:;\"'()״׳")
    return [strip(w) for w in A - B if len(strip(w)) >= 2], [strip(w) for w in B - A if len(strip(w)) >= 2]


def attribution(S, art, art_sp, pre_text, pre_sp, n_pre_units, build, n_masks, rng, score):
    """Lasso of the margin on random keep-masks (p=0.5) over article spans (+ prefix spans except the last one)."""
    U = len(art_sp) + n_pre_units
    masks = [np.ones(U, dtype=bool)] + [rng.random(U) < 0.5 for _ in range(n_masks)]
    ys = []
    for m in masks:
        a_txt = ablate(art, art_sp, m[:len(art_sp)])
        if n_pre_units:
            keep = list(m[len(art_sp):]) + [True]
            p_txt = ablate(pre_text, pre_sp, keep)
        else:
            p_txt = pre_text
        ys.append(score(build(a_txt, p_txt)))
    X, y = np.array(masks, dtype=float), np.array(ys)
    las = LassoCV(cv=5, random_state=0, max_iter=20000).fit(X, y)
    return las.coef_, float(las.score(X, y)), ys[0]


def units_meta(art, art_sp, pre_text, pre_sp, n_pre):
    return ([("art", i, art[a:b]) for i, (a, b) in enumerate(art_sp)] +
            [("prefix", i, pre_text[a:b]) for i, (a, b) in enumerate(pre_sp[:n_pre])])


def top_units(w, meta, support, carrier, sign):
    order = np.argsort(w) if sign < 0 else np.argsort(-w)
    out = []
    for i in order[:5]:
        if (w[i] < 0) if sign < 0 else (w[i] > 0):
            k, idx, txt = meta[i]
            out.append({"kind": k, "idx": idx, "w": round(float(w[i]), 3), "support": k == "art" and idx in support,
                        "carrier": k == "art" and idx in carrier, "text": txt[:160]})
    return out


def decision(S, p_txt, cor, err):
    """Tokenize prefix + sentence JOINTLY (v2.1 fix: separate tokenization inserted a spurious lone '▁' token).
    Returns (context ids up to the first differing token, correct token, error token) or None."""
    sep = " " if p_txt else ""
    jc, je = S.ids(p_txt + sep + cor), S.ids(p_txt + sep + err)
    k = next((i for i, (x, y) in enumerate(zip(jc, je)) if x != y), None)
    return None if k is None else (jc[:k], jc[k], je[k])


def run_error(S, it, a, rng):
    art, prefix = it["article"], it["prefix"].rstrip()
    dec = decision(S, prefix, it["correct_sentence"], it["err_sentence"])
    if dec is None:
        return {"skip": "one continuation is a prefix of the other"}
    base, tc, te = dec
    te_all = S.ids(" " + it["err_sentence"])

    def score(ctx):
        lp = S.last_logp(ctx)
        return (lp[tc] - lp[te]).item()

    full_ctx = S.head_ids(art) + S.ids(prefix)           # natural prefix, for resampling only
    r = {"kind": "error", "tokenization": "joint-v2.1", "div_tok_correct": S.tok.convert_ids_to_tokens(tc),
         "div_tok_error": S.tok.convert_ids_to_tokens(te), "art_tokens": len(S.head_ids(art))}
    r["d_full"] = score(S.head_ids(art) + base)
    r["d_noart"] = score(S.head_ids("") + base)
    r["delta"] = r["d_full"] - r["d_noart"]
    r["lens"] = S.lens(S.head_ids(art) + base, tc, te)
    fin = np.sign(r["lens"][-1])
    r["lens_settle_layer"] = next((i + 1 for i in range(len(r["lens"])) if all(np.sign(v) == fin for v in r["lens"][i:])), None)
    ea, eb = [s.strip() for s in it["edit"].split("->", 1)]
    r["ntok_edit_error"], r["ntok_edit_correct"] = len(S.ids(" " + ea)), len(S.ids(" " + eb))
    err_w, cor_w = diff_words(ea, eb)
    art_sp = spans(art)
    W = [words(art[x:y]) for x, y in art_sp]                     # whole-word matching, not substrings
    support = {i for i, ws in enumerate(W) if any(w in ws for w in cor_w)}
    carrier = {i for i, ws in enumerate(W) if any(w in ws for w in err_w)}
    r["support_source"] = "edit_words" if support else None
    if not support and it.get("source_claim"):
        q = ngrams(it["source_claim"])
        ov = [len(q & ngrams(art[x:y])) / (len(q) or 1) for x, y in art_sp]
        if ov and max(ov) >= 0.7:
            support, r["support_source"] = {int(np.argmax(ov))}, "source_claim_overlap"
    r["n_support"], r["n_carrier"] = len(support), len(carrier)
    r["error_form_in_article"] = bool(support & carrier)
    # suspect item: the "wrong" form is in the article and nothing in the article supports the correction
    r["suspect_item"] = bool(carrier) and not support
    r["support_relpos"] = (min(support) + 0.5) / len(art_sp) if support else None
    pre_sp = spans(prefix)
    n_pre = max(0, len(pre_sp) - 1)
    def build(a_txt, p_txt):
        d = decision(S, p_txt, it["correct_sentence"], it["err_sentence"])
        return S.head_ids(a_txt) + (d[0] if d else base)

    w, r2, d_rebuilt = attribution(S, art, art_sp, prefix, pre_sp, n_pre, build, a.masks, rng, score)
    r["attr_r2"], r["d_rebuilt_all"] = r2, d_rebuilt
    r["rebuild_ok"] = abs(d_rebuilt - r["d_full"]) < 0.05
    meta = units_meta(art, art_sp, prefix, pre_sp, n_pre)
    r["top_to_error"] = top_units(w, meta, support, carrier, -1)
    r["top_to_correct"] = top_units(w, meta, support, carrier, +1)
    r["w_support_sum"] = float(sum(w[i] for i in support))
    gens = S.sample(full_ctx, a.samples, max_new=len(te_all) + 8)
    lab = [classify(g, it["err_sentence"], it["correct_sentence"]) for g in gens]
    r["repro"] = {x: lab.count(x) for x in ("error", "correct", "other")}
    r["repro_examples"] = gens[:3]
    r["labels"] = labels(r, n_samples=a.samples)
    return r


def labels(r, n_samples=None):
    L = []
    if abs(r["d_full"]) < 0.5: L.append("NEAR-TIE")
    if r["d_noart"] < -0.5: L.append("C2-prior")
    if abs(r["delta"]) < 0.5: L.append("C1-article-barely-moves")
    if r["delta"] < -0.5: L.append("C3a-article-pushes-wrong")
    if r.get("rebuild_ok"):
        bad = [u for u in r["top_to_error"] if u["w"] < -0.5 and u["kind"] == "art" and not u["support"]]
        if bad:
            L.append("C3b-unit-pushes-wrong" + ("(carrier)" if any(u["carrier"] for u in bad) else ""))
        if any(u["w"] < -0.5 and u["kind"] == "prefix" for u in r["top_to_error"]):
            L.append("C7-self-conditioning")
    if r.get("ntok_edit_correct", 0) > r.get("ntok_edit_error", 0): L.append("C5-form-cost")
    if n_samples and r.get("repro", {}).get("error") == 0: L.append(f"not-reproduced-0/{n_samples}")
    if r.get("suspect_item") or r.get("error_form_in_article"): L.append("SUSPECT-ITEM")
    return L


def run_controls(S, it, a, rng):
    """Control positions: words in the summary prefix that the model wrote and that also occur in the article."""
    art, prefix = it["article"], it["prefix"].rstrip()
    if len(prefix) < 20:
        return []
    enc = S.tok(prefix, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc.input_ids, enc.offset_mapping
    art_words = words(art)
    toks = S.tok.convert_ids_to_tokens(ids)
    cands = []
    for m in HEB_WORD.finditer(prefix):
        w = m.group().strip("\"'״׳-")
        if len(w) < 4 or w not in art_words:
            continue
        t = next((j for j, (x, y) in enumerate(offs) if x <= m.start() < max(y, x + 1)), None)
        if t is not None and t > 0 and toks[t].startswith("▁"):   # the decision starts a new word
            cands.append((t, w))
    if not cands:
        return []
    pick = [cands[i] for i in sorted(rng.choice(len(cands), size=min(a.controls, len(cands)), replace=False))]
    art_sp = spans(art)
    out = []
    for t, word in pick:
        head = ids[:t]
        chosen = ids[t]
        lp = S.last_logp(S.head_ids(art) + head)
        lp2 = lp.clone(); lp2[chosen] = -1e9
        lp2[~S.word_initial] = -1e9                               # the alternative must also start a new word
        alt = int(torch.argmax(lp2))

        def score(ctx, c=chosen, al=alt):
            l = S.last_logp(ctx)
            return (l[c] - l[al]).item()

        r = {"kind": "control", "word": word, "tok_chosen": S.tok.convert_ids_to_tokens(chosen),
             "tok_alt": S.tok.convert_ids_to_tokens(alt)}
        r["d_full"] = (lp[chosen] - lp[alt]).item()
        r["d_noart"] = score(S.head_ids("") + head)
        r["delta"] = r["d_full"] - r["d_noart"]
        support = {i for i, (x, y) in enumerate(art_sp) if word in words(art[x:y])}
        # attribution over article units only; prefix truncated at the control token is kept whole
        U = len(art_sp)
        masks = [np.ones(U, dtype=bool)] + [rng.random(U) < 0.5 for _ in range(a.cmasks)]
        ys = [score(S.head_ids(ablate(art, art_sp, m)) + head) for m in masks]
        las = LassoCV(cv=5, random_state=0, max_iter=20000).fit(np.array(masks, dtype=float), np.array(ys))
        r["attr_r2"], r["d_rebuilt_all"] = float(las.score(np.array(masks, dtype=float), np.array(ys))), ys[0]
        r["rebuild_ok"] = abs(ys[0] - r["d_full"]) < 0.05
        meta = [("art", i, art[x:y]) for i, (x, y) in enumerate(art_sp)]
        r["top_to_error"] = top_units(las.coef_, meta, support, set(), -1)
        r["labels"] = labels(r)
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--masks", type=int, default=48)
    ap.add_argument("--cmasks", type=int, default=32)
    ap.add_argument("--controls", type=int, default=2)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--ids", default="", help="comma-separated finding ids (smoke tests)")
    a = ap.parse_args()
    wave2 = os.path.join(os.path.dirname(ITEMS), "items_dicta2.json")
    pool = json.load(open(ITEMS)) + (json.load(open(wave2)) if os.path.exists(wave2) else [])
    items = [i for i in pool if i["model"] == CATALOG_NAME and i.get("verdict") != "REJECT" and not i["uncertain"]]
    if a.ids:
        items = [i for i in items if i["finding_id"] in a.ids.split(",")]
    if a.limit:
        items = items[:a.limit]
    done = {json.loads(l)["finding_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    S = Scorer()
    vocab = S.tok.convert_ids_to_tokens(list(range(S.W.shape[0])))
    S.word_initial = torch.tensor([bool(v) and v.startswith("▁") and len(v) > 1 for v in vocab], device=DEV)
    for n, it in enumerate(items, 1):
        if it["finding_id"] in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng(int(re.sub(r"\D", "", str(it["finding_id"])) or 0))
        try:
            r = run_error(S, it, a, rng)
            r["controls"] = run_controls(S, it, a, rng)
        except Exception as e:
            r = {"error": repr(e)}
        r.update({"finding_id": it["finding_id"], "family": it["family"], "edit": it.get("edit"),
                  "model": MODEL_ID, "battery": "v2", "seconds": round(time.time() - t0, 1)})
        with open(a.out, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(items)}] {it['finding_id']} {it['family']} d_full={r.get('d_full')} rebuild_ok={r.get('rebuild_ok')} "
              f"labels={r.get('labels')} controls={[c['labels'] for c in r.get('controls', [])]} {r['seconds']}s", flush=True)
        if DEV == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
