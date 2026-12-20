"""Fair controls (PREREGISTRATION.md, "v2b amendment"): positions where the model wrote a word it copied from the
article AND the article also contains a competing word that the model ranked as a real alternative.
The errors themselves are not re-run: their v2 measurements in results_v2_dictalm2.jsonl are reused.

    ~/.cache/morphevalheb_env/bin/python3 controls_fair.py [--controls 3] [--cmasks 32] [--topk 20] [--ids 164,96]
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from sklearn.linear_model import LassoCV

from battery import CATALOG_NAME, DEV, ITEMS, MODEL_ID, Scorer
from battery_v2 import HEB_WORD, ablate, labels, spans, top_units, words

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "controls_fair_dictalm2.jsonl")
V2 = os.path.join(HERE, "results_v2_dictalm2.jsonl")
HEB_ONLY = re.compile(r"^[א-ת]{2,}$")


@torch.no_grad()
def all_logp(S, ctx, n_prefix):
    """log-probs predicting each of the last n_prefix tokens of ctx (row j predicts ctx[len-n_prefix+j])."""
    x = torch.tensor([ctx], device=DEV)
    h = S.model.model(x).last_hidden_state[0, len(ctx) - n_prefix - 1: len(ctx) - 1]
    return torch.log_softmax(S.head(h), -1)


def first_tok(S, prefix, start, word, ids, t):
    """Token ids of `word` written at prefix[start:], given the prefix tokens ids[:t]; None if tokenization of the
    shared part changes."""
    x = S.ids(prefix[:start] + word)
    return x[t:] if x[:t] == ids[:t] and len(x) > t else None


def run(S, it, a, rng):
    art, prefix = it["article"], it["prefix"].rstrip()
    if len(prefix) < 20:
        return [], 0
    enc = S.tok(prefix, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc.input_ids, enc.offset_mapping
    toks = S.tok.convert_ids_to_tokens(ids)
    art_words = sorted(w for w in words(art) if HEB_ONLY.match(w) and len(w) >= 3)
    art_set = set(art_words)
    head_art = S.head_ids(art)
    LP = all_logp(S, head_art + ids, len(ids))
    cands = []
    for m in HEB_WORD.finditer(prefix):
        w = m.group().strip("\"'״׳-")
        if len(w) < 3 or w not in art_set or not HEB_ONLY.match(w):
            continue
        t = next((j for j, (x, y) in enumerate(offs) if x <= m.start() < max(y, x + 1)), None)
        if t is None or t == 0 or not toks[t].startswith("▁"):
            continue
        n_w = sum(1 for (x, y) in offs[t:] if x < m.start() + len(w))
        if ids[t:t + n_w] != first_tok(S, prefix, m.start(), w, ids, t):
            continue
        top = set(torch.topk(LP[t].masked_fill(~S.word_initial, -1e9), a.topk).indices.tolist())
        rivals = []
        for v in art_words:
            if v == w:
                continue
            vt = first_tok(S, prefix, m.start(), v, ids, t)
            if vt and vt[0] in top:
                rivals.append((LP[t][vt[0]].item(), v, vt))
        if rivals:
            cands.append((t, m.start(), w, ids[t:t + n_w], sorted(rivals, reverse=True)[:a.shortlist]))
    if not cands:
        return [], 0
    pick = [cands[i] for i in sorted(rng.choice(len(cands), size=min(a.controls, len(cands)), replace=False))]
    art_sp = spans(art)
    out = []
    for t, start, word, ctoks, rivals in pick:
        ctx_art = head_art + ids[:t]
        scored = [(S.seq_logp(ctx_art, vt), v, vt) for _, v, vt in rivals]
        wl, alt_word, atoks = max(scored)
        k = next((i for i in range(min(len(ctoks), len(atoks))) if ctoks[i] != atoks[i]), None)
        if k is None:
            continue
        head = ids[:t] + ctoks[:k]
        chosen, alt = ctoks[k], atoks[k]

        def score(ctx, c=chosen, al=alt):
            l = S.last_logp(ctx)
            return (l[c] - l[al]).item()

        r = {"kind": "control_fair", "word": word, "alt_article_word": alt_word, "n_rivals": len(rivals),
             "tok_chosen": S.tok.convert_ids_to_tokens(chosen), "tok_alt": S.tok.convert_ids_to_tokens(alt),
             "word_margin_full": S.seq_logp(ctx_art, ctoks) - wl, "div_index": k,
             "related_form": any(word[i:i + 3] in alt_word for i in range(len(word) - 2)),
             "ntok_edit_correct": len(ctoks), "ntok_edit_error": len(atoks)}
        r["d_full"] = score(head_art + head)
        r["d_noart"] = score(S.head_ids("") + head)
        r["delta"] = r["d_full"] - r["d_noart"]
        support = {i for i, (x, y) in enumerate(art_sp) if word in words(art[x:y])}
        carrier = {i for i, (x, y) in enumerate(art_sp) if alt_word in words(art[x:y])}
        r["n_support"], r["n_carrier"] = len(support), len(carrier)
        U = len(art_sp)
        masks = [np.ones(U, dtype=bool)] + [rng.random(U) < 0.5 for _ in range(a.cmasks)]
        ys = [score(S.head_ids(ablate(art, art_sp, m)) + head) for m in masks]
        X = np.array(masks, dtype=float)
        las = LassoCV(cv=5, random_state=0, max_iter=20000).fit(X, np.array(ys))
        r["attr_r2"], r["d_rebuilt_all"] = float(las.score(X, np.array(ys))), ys[0]
        r["rebuild_ok"] = abs(ys[0] - r["d_full"]) < 0.05
        meta = [("art", i, art[x:y]) for i, (x, y) in enumerate(art_sp)]
        r["top_to_error"] = top_units(las.coef_, meta, support, carrier, -1)
        r["labels"] = labels(r)
        out.append(r)
    return out, len(cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controls", type=int, default=3)
    ap.add_argument("--cmasks", type=int, default=32)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--shortlist", type=int, default=4)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    keep = {r["finding_id"] for r in map(json.loads, open(V2)) if "SUSPECT-ITEM" not in r.get("labels", ["SUSPECT-ITEM"])}
    wave2 = os.path.join(os.path.dirname(ITEMS), "items_dicta2.json")
    pool = json.load(open(ITEMS)) + json.load(open(wave2))
    items = [i for i in pool if i["model"] == CATALOG_NAME and i.get("verdict") != "REJECT" and not i["uncertain"]
             and i["finding_id"] in keep]
    if a.ids:
        items = [i for i in items if i["finding_id"] in a.ids.split(",")]
    done = {json.loads(l)["finding_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    S = Scorer()
    vocab = S.tok.convert_ids_to_tokens(list(range(S.W.shape[0])))
    S.word_initial = torch.tensor([bool(v) and v.startswith("▁") and len(v) > 1 for v in vocab], device=DEV)
    for n, it in enumerate(items, 1):
        if it["finding_id"] in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng(1000 + int(re.sub(r"\D", "", str(it["finding_id"])) or 0))
        try:
            ctr, n_c = run(S, it, a, rng)
            r = {"controls_fair": ctr, "n_eligible": n_c}
        except Exception as e:
            r = {"error": repr(e)}
        r.update({"finding_id": it["finding_id"], "model": MODEL_ID, "seconds": round(time.time() - t0, 1)})
        with open(a.out, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(items)}] {it['finding_id']} eligible={r.get('n_eligible')} "
              f"{[(c['word'], c['alt_article_word'], round(c['d_full'], 2), c['rebuild_ok']) for c in r.get('controls_fair', [])]} "
              f"{r.get('error', '')} {r['seconds']}s", flush=True)
        if DEV == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
