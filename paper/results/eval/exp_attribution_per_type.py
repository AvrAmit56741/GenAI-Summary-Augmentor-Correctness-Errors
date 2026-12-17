"""Per-category token attribution for the MULTILABEL error detector (Setup 2), vs. the binary verifier.

exp_attribution.py / exp_type_examples.py attribute only the binary verifier's contradiction-minus-entailment
margin, then group results by injected type post hoc (docs/experiments.md SS12, SS12c). SS12c found that
co-injected negations dominate that single score. Here we attribute each error family's OWN logit in
hebrew-multilabel-correctness-error-detection, as served: input = (article, one claim), claims = summary sentences.

For each MAFAT-Aug negative with a matching gold summary, and each claim containing >= 1 edited word
(word-level diff vs. gold, as in exp_attribution.py), we compute |gradient x input| per claim word for:
  - every injected family's head (head_injected=True)
  - two random NON-injected family heads (control; head_injected=False)
  - the binary verifier's margin on the same (article, claim) pair (head="__binary__"; baseline)
and record whether the top word is an edited word, whether it is an injected negation word, and word-level AUC.

    python exp_attribution_per_type.py sample [N]   -> attribution_per_type.csv   (same 171-summary sample order)
    python exp_attribution_per_type.py examples     -> attribution_per_type_examples.json (SS12c's 20 uids, top-5 per head)
    python exp_attribution_per_type.py report       -> printed summary tables
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
_argv, sys.argv = sys.argv, sys.argv[:1]   # exp_attribution parses argv at import time
from exp_attribution import edited_word_idx, words_with_spans  # noqa: E402
sys.argv = _argv

OUT = os.path.join(R.HERE, "attribution_per_type.csv")
OUT_EX = os.path.join(R.HERE, "attribution_per_type_examples.json")
BIN_SAMPLE = os.path.join(R.HERE, "attribution.csv")
ML_NAME = "hebrew-multilabel-correctness-error-detection"
BIN_NAME = "NLI-hebrew-binary-correctness-metric"
NEG_WORDS = {"לא", "אין", "אינו", "אינה", "אינם", "אינן", "אינני", "איננו", "בלי", "ללא", "מעולם", "שלא", "ולא", "כלא", "אך-לא"}
N_CONTROL = 2
# SS12c examples: per type, the negative with the fewest co-injected types (from exp_type_examples.py)
TYPE_UIDS = {
    "construct_state_confusion": 3131,
    "directional_preposition_swap": 3843,
    "entity_date_swap": 2774,
    "entity_event_swap": 3120,
    "entity_location_swap": 3122,
    "entity_organization_swap": 3343,
    "entity_person_swap": 3147,
    "entity_title_swap": 3343,
    "hebrew_root_pattern_confusion": 2808,
    "homographic_gender_errors": 3394,
    "idiom_collocation_corruption": 3001,
    "measure_unit_swap": 3151,
    "morphological_connective_confusion": 2828,
    "noun_gender_swap": 3977,
    "pronoun_reference_errors": 3553,
    "specificity_shift_errors": 3355,
    "verb_gender_swap": 3365,
    "verb_tense_swap": 2809,
    "number_swap": 2953,
    "sentence_negation": 3360,
}


def is_neg(w):
    w = re.sub(r"[^֐-׿\-]", "", w)
    return w in NEG_WORDS or w.startswith("לא-")


def claim_spans(text):
    """Character spans of split_claims(text), in order."""
    spans, cur = [], 0
    for c in R.split_claims(text):
        a = text.find(c, cur)
        spans.append((a, a + len(c)))
        cur = a + len(c)
    return spans


class Attributor:
    def __init__(self, name, max_len):
        self.tok, self.model = R.load_cls(name)
        self.max_len = max_len
        self.dev = R.device()
        self.cap = {}
        self.model.model.encoder.register_forward_hook(lambda m, i, o: self.cap.__setitem__("emb", o))
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

    def run(self, premise, claim, targets):
        """targets: dict name -> fn(logits) -> scalar. Returns (word list, {name: word |gxi| array}, logits)."""
        enc = self.tok(premise, claim, return_tensors="pt", truncation="only_first", max_length=self.max_len,
                       return_offsets_mapping=True)
        seq = enc.sequence_ids(0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = enc.to(self.dev)
        self.model.zero_grad()
        logits = self.model(**enc).logits[0]
        e = self.cap["emb"]
        spans = words_with_spans(claim)
        out = {}
        names = list(targets)
        for k, nm in enumerate(names):
            g, = torch.autograd.grad(targets[nm](logits), e, retain_graph=k < len(names) - 1)
            gxi = (g[0] * e[0]).sum(-1).detach().abs().float().cpu().numpy()
            w = np.full(len(spans), -np.inf)
            wi = 0
            for t, (sid, (a, b)) in enumerate(zip(seq, offsets)):
                if sid != 1 or a == b:
                    continue
                while wi < len(spans) and spans[wi][2] <= a:
                    wi += 1
                if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
                    w[wi] = max(w[wi], gxi[t])
            out[nm] = w
        return [s[0] for s in spans], out, logits.detach().float().cpu()


def claims_with_edits(gold_text, hyp):
    """Yield (claim_text, set of edited word indices local to the claim)."""
    edited, _ = edited_word_idx(gold_text, hyp)
    wsp = words_with_spans(hyp)
    for a, b in claim_spans(hyp):
        idx = [i for i, (_, s, _) in enumerate(wsp) if a <= s < b]
        if not idx:
            continue
        local = {j for j, i in enumerate(idx) if i in edited}
        if local and len(local) < len(idx):
            yield hyp[a:b], local


def load():
    d = R.load_bench()
    mafat = d[d.part == "MAFAT-Aug"]
    gold = mafat[(mafat.y == 1) & mafat.method.isna()].drop_duplicates("doc_id").set_index("doc_id").hypothesis
    return mafat, gold


def sample(n):
    mafat, gold = load()
    uids = pd.read_csv(BIN_SAMPLE).uid.tolist()[:n]       # same summaries as the paper's 171-sample
    ml, bn = Attributor(ML_NAME, 3072), Attributor(BIN_NAME, 3072)
    done = set(pd.read_csv(OUT).uid) if os.path.exists(OUT) else set()
    rng = np.random.default_rng(7)
    for k, uid in enumerate(uids):
        if uid in done:
            continue
        r = mafat[mafat.uid == uid].iloc[0]
        injected = [t for t in str(r.error_types).split(",") if t in ml.labels]
        rows = []
        for ci, (claim, local) in enumerate(claims_with_edits(gold[r.doc_id], r.hypothesis)):
            others = [t for t in ml.labels if t not in injected]
            control = list(rng.choice(others, size=min(N_CONTROL, len(others)), replace=False))
            heads = injected + control
            tg = {h: (lambda lg, j=ml.labels.index(h): lg[j]) for h in heads}
            words, attr, logits = ml.run(r.premise, claim, tg)
            _, battr, blog = bn.run(r.premise, claim, {"__binary__": lambda lg: lg[0] - lg[1]})
            attr.update(battr)
            neg_edit = {j for j in local if is_neg(words[j])}
            for h, w in attr.items():
                ok = np.isfinite(w)
                if ok.sum() < 3:
                    continue
                lab = np.array([j in local for j in range(len(words))])[ok]
                isneg = np.array([j in neg_edit for j in range(len(words))])[ok]
                top = int(np.argmax(w[ok]))
                rows.append({
                    "uid": uid, "claim": ci, "head": h,
                    "head_injected": h in injected or h == "__binary__",
                    "error_types": r.error_types, "n_words": int(ok.sum()), "n_edited": int(lab.sum()),
                    "claim_has_neg_edit": bool(len(neg_edit)), "claim_has_nonneg_edit": bool(len(local - neg_edit)),
                    "chance_top1": float(lab.mean()),
                    "top1_hit": bool(lab[top]), "top1_is_neg_edit": bool(isneg[top]),
                    "top1_word": [x for x, o in zip(words, ok) if o][top],
                    "auc": float(roc_auc_score(lab, w[ok])) if 0 < lab.sum() < len(lab) else np.nan,
                    "prob": float(torch.sigmoid(logits[ml.labels.index(h)])) if h in ml.labels
                    else float(blog[0] > blog[1]),
                })
        if rows:
            R.append(OUT, rows)
        print(f"{k + 1}/{len(uids)} uid={uid} claims={len({x['claim'] for x in rows})}", flush=True)


def examples():
    mafat, gold = load()
    ml, bn = Attributor(ML_NAME, 3072), Attributor(BIN_NAME, 3072)
    res = {}
    for typ, uid in TYPE_UIDS.items():
        r = mafat[mafat.uid == uid].iloc[0]
        injected = [t for t in str(r.error_types).split(",") if t in ml.labels]
        claims = []
        for claim, local in claims_with_edits(gold[r.doc_id], r.hypothesis):
            tg = {h: (lambda lg, j=ml.labels.index(h): lg[j]) for h in injected}
            words, attr, logits = ml.run(r.premise, claim, tg)
            _, battr, _ = bn.run(r.premise, claim, {"__binary__": lambda lg: lg[0] - lg[1]})
            attr.update(battr)
            top5 = {}
            for h, w in attr.items():
                order = [j for j in np.argsort(-w) if np.isfinite(w[j])][:5]
                top5[h] = [(words[j], round(float(w[j]), 4), j in local, is_neg(words[j]) and j in local) for j in order]
            claims.append({"claim": claim, "edited_words": [words[j] for j in sorted(local)],
                           "probs": {h: round(float(torch.sigmoid(logits[ml.labels.index(h)])), 3) for h in injected},
                           "top5": top5})
        res[typ] = {"uid": uid, "error_types": r.error_types, "claims": claims}
        print("done", typ, uid, flush=True)
    with open(OUT_EX, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def report():
    df = pd.read_csv(OUT)
    df["kind"] = np.where(df["head"] == "__binary__", "binary", np.where(df.head_injected, "injected head", "control head"))
    print(f"summaries {df.uid.nunique()}  claims {df.groupby(['uid', 'claim']).ngroups}  rows {len(df)}\n")
    g = df.groupby("kind").agg(n=("uid", "size"), top1_hit=("top1_hit", "mean"), chance=("chance_top1", "mean"),
                               auc=("auc", "mean"), top1_neg=("top1_is_neg_edit", "mean"))
    print("All claims\n", g.round(3), "\n")
    # Masking test: claims with BOTH a negation edit and a non-negation edit; non-negation heads only
    m = df[df.claim_has_neg_edit & df.claim_has_nonneg_edit & (df["head"] != "sentence_negation")]
    print("Claims with a negation edit AND another edit (excluding the sentence_negation head)\n",
          m.groupby("kind").agg(n=("uid", "size"), top1_hit=("top1_hit", "mean"),
                                top1_is_negation=("top1_is_neg_edit", "mean"),
                                top1_nonneg_edit=("top1_hit", lambda s: (s & ~m.loc[s.index, "top1_is_neg_edit"]).mean())
                                ).round(3), "\n")
    inj = df[df.kind == "injected head"]
    b = df[df.kind == "binary"].set_index(["uid", "claim"])
    inj = inj.join(b[["top1_hit", "auc"]].rename(columns=lambda c: c + "_bin"), on=["uid", "claim"])
    agg = dict(n=("uid", "size"), head_top1=("top1_hit", "mean"), bin_top1=("top1_hit_bin", "mean"),
               head_auc=("auc", "mean"), bin_auc=("auc_bin", "mean"), mean_prob=("prob", "mean"))
    print("Per family (injected head vs binary, same claims)\n",
          inj.groupby("head").agg(**agg).sort_values("n", ascending=False).round(3), "\n")
    # error_types is summary-level, so a head is also scored on claims without its own edit; restrict to firing heads
    f = df[(df.kind != "binary") & (df.prob > 0.5)]
    print("Heads that fire (p > 0.5): injected vs control\n",
          f.groupby("kind").agg(n=("uid", "size"), top1_hit=("top1_hit", "mean"), chance=("chance_top1", "mean"),
                                auc=("auc", "mean"), top1_neg=("top1_is_neg_edit", "mean")).round(3), "\n")
    fi = inj[inj.prob > 0.5]
    print("Per family, firing injected heads only\n",
          fi.groupby("head").agg(**agg).sort_values("n", ascending=False).round(3))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sample"
    if mode == "sample":
        sample(int(sys.argv[2]) if len(sys.argv) > 2 else 171)
    elif mode == "examples":
        examples()
    else:
        report()
