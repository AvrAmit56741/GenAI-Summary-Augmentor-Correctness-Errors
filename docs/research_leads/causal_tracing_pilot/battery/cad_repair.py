"""Repair test (PREREGISTRATION.md, "v3 amendment"): does context-aware decoding (CAD) fix the errors whose article
pushes the right way (class D), and fail on those whose article pushes the wrong way (classes A, B)?
The main test starts at the decision point (summary prefix + the words shared by both forms); free generation from
the summary prefix (a=0 and the largest a) is secondary. Also, for class A only: regenerate with the misleading article sentence removed.

CAD (Shi et al. 2024): log p_cad = (1 + a) * log p(.|article, prefix) - a * log p(.|no article, prefix), renormalised,
then the original sampling settings (T=0.2, top-p 0.9). a=0 is ordinary sampling.

    ~/.cache/morphevalheb_env/bin/python3 cad_repair.py [--samples 20] [--alphas 0,0.5,1] [--ids 164,95]
"""
import argparse
import json
import os
import re
import time

import torch

from battery import CATALOG_NAME, DEV, ITEMS, MODEL_ID, Scorer, classify
from battery_v2 import ablate, decision, spans

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "cad_repair_dictalm2.jsonl")
V2 = os.path.join(HERE, "results_v2_dictalm2.jsonl")  # must be the v2.1 (joint-tokenization) rerun


def cls(r, T=0.5):
    p, d = r["d_noart"], r["delta"]
    if p > T: return "A"
    if p < -T and d < -T: return "B"
    if p < -T and abs(d) <= T: return "C"
    if p < -T and d > T: return "D"
    return "E"


@torch.no_grad()
def prefill(S, ctx, bs):
    out = S.model.model(torch.tensor([ctx] * bs, device=DEV), use_cache=True)
    return out.last_hidden_state[:, -1], out.past_key_values


@torch.no_grad()
def step(S, tok, past):
    out = S.model.model(tok, past_key_values=past, use_cache=True)
    return out.last_hidden_state[:, -1], out.past_key_values


def top_p_sample(logp, temp=0.2, top_p=0.9):
    probs = torch.softmax(logp / temp, -1)
    sp, si = torch.sort(probs, descending=True, dim=-1)
    keep = torch.cumsum(sp, -1) - sp < top_p
    sp = sp * keep
    pick = torch.multinomial(sp / sp.sum(-1, keepdim=True), 1)
    return si.gather(-1, pick)


@torch.no_grad()
def cad_sample(S, full_ctx, noart_ctx, alpha, n, max_new, bs=5, shared=(), skip=0):
    full_ctx, noart_ctx = full_ctx + list(shared), noart_ctx + list(shared)
    outs, firsts = [], []
    for b0 in range(0, n, bs):
        m = min(bs, n - b0)
        hf, pf = prefill(S, full_ctx, m)
        hn, pn = prefill(S, noart_ctx, m) if alpha else (None, None)
        toks = []
        for _ in range(max_new):
            lp = torch.log_softmax(S.head(hf), -1)
            if alpha:
                lp = torch.log_softmax((1 + alpha) * lp - alpha * torch.log_softmax(S.head(hn), -1), -1)
            t = top_p_sample(lp)
            toks.append(t)
            hf, pf = step(S, t, pf)
            if alpha:
                hn, pn = step(S, t, pn)
        seq = torch.cat(toks, -1).tolist()
        firsts += [x[0] for x in seq]
        outs += [S.tok.decode(list(shared)[skip:] + s, skip_special_tokens=True) for s in seq]
        del pf, pn
        if DEV == "mps":
            torch.mps.empty_cache()
    return (outs, firsts) if shared else outs


def tally_tok(firsts, tc, te):
    return {"error": sum(f == te for f in firsts), "correct": sum(f == tc for f in firsts),
            "other": sum(f not in (tc, te) for f in firsts)}


def tally(gens, it):
    lab = [classify(g, it["err_sentence"], it["correct_sentence"]) for g in gens]
    return {x: lab.count(x) for x in ("error", "correct", "other")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--alphas", default="0,0.5,1")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--ids", default="")
    ap.add_argument("--v2", default=V2)
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    V = {r["finding_id"]: r for r in map(json.loads, open(a.v2)) if "SUSPECT-ITEM" not in r.get("labels", ["SUSPECT-ITEM"])}
    wave2 = os.path.join(os.path.dirname(ITEMS), "items_dicta2.json")
    pool = json.load(open(ITEMS)) + json.load(open(wave2))
    items = [i for i in pool if i["model"] == CATALOG_NAME and i.get("verdict") != "REJECT" and not i["uncertain"]
             and i["finding_id"] in V]
    if a.ids:
        items = [i for i in items if i["finding_id"] in a.ids.split(",")]
    done = {json.loads(l)["finding_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    S = Scorer()
    for n, it in enumerate(items, 1):
        fid = it["finding_id"]
        if fid in done:
            continue
        t0 = time.time()
        torch.manual_seed(int(re.sub(r"\D", "", fid) or 0))
        v = V[fid]
        art, prefix = it["article"], it["prefix"].rstrip()
        max_new = len(S.ids(" " + it["err_sentence"])) + 8
        full_ctx, noart_ctx = S.head_ids(art) + S.ids(prefix), S.head_ids("") + S.ids(prefix)
        base, tc, te = decision(S, prefix, it["correct_sentence"], it["err_sentence"])  # joint tokenization (v2.1)
        pre_ids = S.ids(prefix)
        skip = len(pre_ids) if base[:len(pre_ids)] == pre_ids else 0  # decode only the sentence part
        r_skip_ok = bool(skip)
        r = {"finding_id": fid, "family": it["family"], "cls": cls(v), "d_full": v["d_full"], "d_noart": v["d_noart"],
             "delta": v["delta"], "max_new": max_new, "n_decision_ctx": len(base), "text_scoring_ok": r_skip_ok, "cad": {}, "free": {}}
        try:
            for al in alphas:
                gens, fst = cad_sample(S, S.head_ids(art), S.head_ids(""), al, a.samples, max_new, shared=base, skip=skip)
                r["cad"][str(al)] = {**tally_tok(fst, tc, te), "text": tally(gens, it), "examples": gens[:2]}
            for al in (alphas[0], alphas[-1]):  # secondary: free generation from the summary prefix
                gens = cad_sample(S, full_ctx, noart_ctx, al, a.samples, max_new)
                r["free"][str(al)] = {**tally(gens, it), "examples": gens[:2]}
            if r["cls"] == "A":  # remove the strongest non-support article sentence pushing to the error
                bad = next((u for u in v["top_to_error"] if u["kind"] == "art" and not u["support"] and u["w"] < -0.5), None)
                if bad:
                    sp = spans(art)
                    keep = [i != bad["idx"] for i in range(len(sp))]
                    gens, fst = cad_sample(S, S.head_ids(ablate(art, sp, keep)), S.head_ids(""), 0.0, a.samples, max_new,
                                           shared=base, skip=skip)
                    r["remove_sentence"] = {"idx": bad["idx"], "w": bad["w"], "sentence": bad["text"],
                                            **tally_tok(fst, tc, te), "text": tally(gens, it),
                                            "examples": gens[:2]}
        except Exception as e:
            r["error"] = repr(e)
        r["model"], r["seconds"] = MODEL_ID, round(time.time() - t0, 1)
        with open(a.out, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(items)}] {fid} {r['cls']} " + " ".join(f"a={k}:{x['error']}/{x['correct']}/{x['other']}"
              for k, x in r["cad"].items()) + " free " + " ".join(f"{k}:{x['error']}/{x['correct']}/{x['other']}" for k, x in r["free"].items()) + (f" remove:{r['remove_sentence']['error']}/{r['remove_sentence']['correct']}"
              if "remove_sentence" in r else "") + f" {r.get('error', '')} {r['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
