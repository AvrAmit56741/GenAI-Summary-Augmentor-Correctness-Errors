"""Root-cause battery v1 (see PREREGISTRATION.md): run every measurement on the model that made each error.

    ~/.cache/morphevalheb_env/bin/python3 battery.py [--limit N] [--masks 64] [--samples 20]

Input : paper/results/eval/posttrain_audit/items.json (verified DictaLM 2.0 items)
Output: battery/results_dictalm2.jsonl (one line per item, resumable)
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ITEMS = os.path.join(REPO, "paper/results/eval/posttrain_audit/items.json")
OUT = os.path.join(HERE, "results_dictalm2.jsonl")
MODEL_ID = "dicta-il/dictalm2.0-instruct"
CATALOG_NAME = "DictaLM 2.0"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
# verbatim from summary_augmentation/summary_generator_open_llm.py::summary_dicta (incl. its spacing)
PROMPT = ("סכם את המאמר הבא בעברית באורך של150  עד 200 מילים, תוך התמקדות ברעיונות המרכזיים בלבד.\n\n"
          "<תחילת הטקסט לסיכום>\n{article}\n<סוף הטקסט לסיכום>")


def split_sents(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def ngrams(s, n=4):
    s = re.sub(r"\s+", " ", s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


class Scorer:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(DEV).eval()
        self.W = self.model.lm_head.weight.float()  # LM head in fp32: bf16 logits are too coarse for margins

    def head(self, h):
        return h.float() @ self.W.T

    def head_ids(self, article):
        msgs = [{"role": "user", "content": PROMPT.format(article=article)}]
        return self.tok.apply_chat_template(msgs, tokenize=True)

    def ids(self, text):
        return self.tok(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def last_logp(self, ids):
        x = torch.tensor([ids], device=DEV)
        h = self.model.model(x).last_hidden_state[0, -1]
        return torch.log_softmax(self.head(h), -1)

    @torch.no_grad()
    def seq_logp(self, ctx, tgt):
        x = torch.tensor([ctx + tgt], device=DEV)
        pos = torch.arange(len(ctx) - 1, x.shape[1] - 1, device=DEV)
        h = self.model.model(x).last_hidden_state[0, pos]
        lp = torch.log_softmax(self.head(h), -1)
        return lp[torch.arange(len(pos), device=DEV), x[0, len(ctx):]].sum().item()

    def div(self, ctx, shared, tc, te):
        lp = self.last_logp(ctx + shared)
        return (lp[tc] - lp[te]).item()

    @torch.no_grad()
    def lens(self, ids, tc, te):
        x = torch.tensor([ids], device=DEV)
        hs = self.model(x, output_hidden_states=True).hidden_states
        out = []
        for i, h in enumerate(hs[1:], start=1):
            v = h[0, -1]
            if i < len(hs) - 1:
                v = self.model.model.norm(v)
            lp = torch.log_softmax(self.head(v), -1)
            out.append(round((lp[tc] - lp[te]).item(), 4))
        return out

    @torch.no_grad()
    def sample(self, ids, n, max_new, batch=10):
        outs = []
        x = torch.tensor([ids], device=DEV)
        for _ in range(0, n, batch):
            g = self.model.generate(x, do_sample=True, temperature=0.2, top_p=0.9, max_new_tokens=max_new,
                                    num_return_sequences=min(batch, n - len(outs)),
                                    pad_token_id=self.tok.eos_token_id)
            outs += [self.tok.decode(r[len(ids):], skip_special_tokens=True) for r in g]
        return outs


def classify(gen, err, cor):
    """'error' / 'correct' / 'other' by the first character where err and cor differ."""
    j = next((k for k, (a, b) in enumerate(zip(err, cor)) if a != b), min(len(err), len(cor)))
    g = gen.strip()
    if g[:j] != err[:j]:
        return "other"
    e, c = err[j:j + 6], cor[j:j + 6]
    if e and g[j:].startswith(e):
        return "error"
    if c and g[j:].startswith(c):
        return "correct"
    return "other"


def run_item(S, it, n_masks, n_samples, rng):
    art, prefix = it["article"], it["prefix"].rstrip()
    sep = " " if prefix else ""
    tc_all, te_all = S.ids(sep + it["correct_sentence"]), S.ids(sep + it["err_sentence"])
    k = next((i for i, (a, b) in enumerate(zip(tc_all, te_all)) if a != b), None)
    if k is None:
        return {"skip": "one continuation is a prefix of the other"}
    shared, tc, te = tc_all[:k], tc_all[k], te_all[k]
    pre_ids = S.ids(prefix)
    full_ctx = S.head_ids(art) + pre_ids
    noart_ctx = S.head_ids("") + pre_ids
    r = {"div_tok_correct": S.tok.convert_ids_to_tokens(tc), "div_tok_error": S.tok.convert_ids_to_tokens(te),
         "shared_tokens": k, "art_tokens": len(S.head_ids(art))}
    r["d_full"] = S.div(full_ctx, shared, tc, te)
    r["d_noart"] = S.div(noart_ctx, shared, tc, te)
    r["delta"] = r["d_full"] - r["d_noart"]
    r["seq_full"] = S.seq_logp(full_ctx, tc_all) - S.seq_logp(full_ctx, te_all)
    r["seq_noart"] = S.seq_logp(noart_ctx, tc_all) - S.seq_logp(noart_ctx, te_all)
    r["lens"] = S.lens(full_ctx + shared, tc, te)
    final = np.sign(r["lens"][-1])
    r["lens_settle_layer"] = next((i + 1 for i in range(len(r["lens"]))
                                   if all(np.sign(v) == final for v in r["lens"][i:])), None)
    # form cost (edit "error -> correct")
    if "->" in it.get("edit", ""):
        a, b = [s.strip() for s in it["edit"].split("->", 1)]
        r["ntok_edit_error"], r["ntok_edit_correct"] = len(S.ids(" " + a)), len(S.ids(" " + b))
    # evidence position
    asents = split_sents(art)
    q = ngrams(it.get("source_claim", ""))
    ov = [len(q & ngrams(s)) / (len(q) or 1) for s in asents]
    ev = int(np.argmax(ov)) if ov else None
    r["n_art_sents"], r["evidence_idx"] = len(asents), ev
    r["evidence_relpos"] = (ev + 0.5) / len(asents) if asents else None
    r["evidence_overlap"] = max(ov) if ov else None
    # M3: random source masks; units = article sentences + prefix sentences except the last (current) one
    psents = split_sents(prefix)
    keep_last = psents[-1] if psents else ""
    psents = psents[:-1]
    U = len(asents) + len(psents)
    masks = [np.ones(U, dtype=bool)] + [rng.random(U) < 0.5 for _ in range(n_masks)]
    ys = []
    for m in masks:
        a_txt = " ".join(s for s, keep in zip(asents, m[:len(asents)]) if keep)
        p_txt = " ".join([s for s, keep in zip(psents, m[len(asents):]) if keep] + [keep_last])
        ctx = S.head_ids(a_txt) + S.ids(p_txt)
        ys.append(S.div(ctx, shared, tc, te))
    X, y = np.array(masks, dtype=float), np.array(ys)
    from sklearn.linear_model import LassoCV
    las = LassoCV(cv=5, random_state=0, max_iter=20000).fit(X, y)
    w = las.coef_
    r["attr_intercept"], r["attr_r2"] = float(las.intercept_), float(las.score(X, y))
    r["d_rebuilt_all"] = ys[0]
    units = [("art", i, s) for i, s in enumerate(asents)] + [("prefix", i, s) for i, s in enumerate(psents)]
    order = np.argsort(w)
    r["attr_top_error"] = [{"kind": units[i][0], "idx": units[i][1], "w": round(float(w[i]), 3),
                            "is_evidence": units[i][0] == "art" and units[i][1] == ev, "text": units[i][2][:160]}
                           for i in order[:5] if w[i] < 0]
    r["attr_top_correct"] = [{"kind": units[i][0], "idx": units[i][1], "w": round(float(w[i]), 3),
                              "is_evidence": units[i][0] == "art" and units[i][1] == ev, "text": units[i][2][:160]}
                             for i in order[::-1][:5] if w[i] > 0]
    r["w_evidence"] = float(w[ev]) if ev is not None else None
    # M7: reproduction from the real context
    gens = S.sample(full_ctx, n_samples, max_new=len(te_all) + 8)
    lab = [classify(g, it["err_sentence"], it["correct_sentence"]) for g in gens]
    r["repro"] = {x: lab.count(x) for x in ("error", "correct", "other")}
    r["repro_examples"] = gens[:3]
    # labels (frozen rules)
    L = []
    if abs(r["d_full"]) < 0.5: L.append("NEAR-TIE")
    if r["d_noart"] < -0.5: L.append("C2-prior")
    if r["delta"] < 0.5: L.append("C1-article-underused")
    if any(u["w"] < -0.5 and u["kind"] == "art" and not u["is_evidence"] for u in r["attr_top_error"]):
        L.append("C3-misleading-source")
    if any(u["w"] < -0.5 and u["kind"] == "prefix" for u in r["attr_top_error"]):
        L.append("C7-self-conditioning")
    if r.get("ntok_edit_correct", 0) > r.get("ntok_edit_error", 0): L.append("C5-form-cost")
    if r["repro"]["error"] == 0: L.append("not-reproduced-0/%d" % n_samples)
    r["labels"] = L
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--masks", type=int, default=64)
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    wave2 = os.path.join(os.path.dirname(ITEMS), "items_dicta2.json")  # fuzzy-located wave, 3-reviewer majority
    pool = json.load(open(ITEMS)) + (json.load(open(wave2)) if os.path.exists(wave2) else [])
    items = [i for i in pool if i["model"] == CATALOG_NAME
             and i.get("verdict") != "REJECT" and not i["uncertain"]]
    if a.limit:
        items = items[:a.limit]
    done = {json.loads(l)["finding_id"] for l in open(a.out)} if os.path.exists(a.out) else set()
    S = Scorer()
    for n, it in enumerate(items, 1):
        if it["finding_id"] in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng(int(re.sub(r"\D", "", str(it["finding_id"])) or 0))
        try:
            r = run_item(S, it, a.masks, a.samples, rng)
        except Exception as e:  # keep going; record the failure
            r = {"error": repr(e)}
        r.update({"finding_id": it["finding_id"], "family": it["family"], "edit": it.get("edit"),
                  "model": MODEL_ID, "seconds": round(time.time() - t0, 1)})
        with open(a.out, "a") as fh:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{n}/{len(items)}] {it['finding_id']} {it['family']} d_full={r.get('d_full')} "
              f"d_noart={r.get('d_noart')} labels={r.get('labels')} {r['seconds']}s", flush=True)
        if DEV == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
