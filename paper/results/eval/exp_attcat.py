"""Does last-layer AttCAT localize the injected edit better than gradient x input (exp_attribution.py)?

AttCAT (Qiang et al. 2022): a token's score is the attention it RECEIVES in one layer (mean over
heads and query positions) times the dot product of its hidden state at that layer with the
gradient of the target logit w.r.t. that hidden state -- Grad-CAM's activation-times-gradient rule
carried over to transformers. Restricted here to the LAST encoder layer only (one forward + one
backward pass, no masked re-runs), following the standard finding that early-layer attention-sink
tokens swamp an all-layer sum on deep encoders.

Exact same sample, same word-aggregation, same two metrics (top-1 hit, AUC) as exp_attribution.py,
for a direct, apples-to-apples comparison against gxi/abs/ig -> results/eval/attribution_attcat.csv

    python exp_attcat.py [N]
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
from exp_attribution import edited_word_idx, words_with_spans  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 171
OUT = os.path.join(R.HERE, "attribution_attcat.csv")


def attcat_token_scores(model, enc):
    """Per-token last-layer AttCAT score toward the contradiction-vs-entailment MARGIN (logits[0]-
    logits[1]), same target as exp_attribution.py's gxi/abs/ig, for one encoded pair. Needs
    output_attentions + output_hidden_states + autograd enabled."""
    model.zero_grad()
    out = model(**enc, output_attentions=True, output_hidden_states=True)
    last_hidden = out.hidden_states[-1]              # [1, T, H], the tensor attentions[-1] acts on
    if not last_hidden.requires_grad:
        raise RuntimeError("hidden states carry no gradient -- is the model in no_grad()?")
    margin = out.logits[0, 0] - out.logits[0, 1]
    (grad,) = torch.autograd.grad(margin, last_hidden, retain_graph=False)
    attn_received = out.attentions[-1][0].mean(dim=(0, 1))          # [T]: mean over heads, query positions
    act_x_grad = (grad[0] * last_hidden[0]).sum(-1)                 # [T]
    return (attn_received * act_x_grad).detach().float().cpu().numpy(), out.logits[0].detach()


def main():
    d = R.load_bench()
    mafat = d[d.part == "MAFAT-Aug"]
    gold = mafat[(mafat.y == 1) & mafat.method.isna()].drop_duplicates("doc_id").set_index("doc_id").hypothesis
    neg = mafat[(mafat.y == 0) & mafat.doc_id.isin(gold.index)].sample(frac=1, random_state=7)  # same seed/order as exp_attribution.py
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    dev = R.device()

    rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) else []
    done_uids = {x["uid"] for x in rows}
    for r in neg.itertuples():
        if len(rows) >= N:
            break
        if r.uid in done_uids:
            continue
        edited, n_words = edited_word_idx(gold[r.doc_id], r.hypothesis)
        if not edited or n_words < 5 or len(edited) == n_words:
            continue
        enc = tok(r.premise, r.hypothesis, return_tensors="pt", truncation="only_first", max_length=3072,
                  return_offsets_mapping=True)
        seq = enc.sequence_ids(0)
        offsets = enc.pop("offset_mapping")[0].tolist()
        enc = enc.to(dev)
        scores, logits = attcat_token_scores(model, enc)
        margin = float(logits[0] - logits[1])

        spans = words_with_spans(r.hypothesis)
        word_score = np.full(len(spans), -np.inf)
        word_abs = np.full(len(spans), -np.inf)
        wi = 0
        for t, (sid, (a, b)) in enumerate(zip(seq, offsets)):
            if sid != 1 or a == b:
                continue
            while wi < len(spans) and spans[wi][2] <= a:
                wi += 1
            if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
                word_score[wi] = max(word_score[wi], scores[t])
                word_abs[wi] = max(word_abs[wi], abs(scores[t]))
        ok = np.isfinite(word_score)
        if ok.sum() < 5:
            continue
        lab = np.array([i in edited for i in range(len(spans))])[ok]
        row = {"uid": r.uid, "error_types": r.error_types, "n_words": int(ok.sum()), "n_edited": int(lab.sum()),
               "pred_unfaithful": bool(margin > 0), "chance_top1": float(lab.mean()),
               "attcat_top1_hit": bool(lab[np.argmax(word_score[ok])]),
               "attcat_auc": float(roc_auc_score(lab, word_score[ok])) if 0 < lab.sum() < len(lab) else np.nan,
               "attcat_abs_top1_hit": bool(lab[np.argmax(word_abs[ok])]),
               "attcat_abs_auc": float(roc_auc_score(lab, word_abs[ok])) if 0 < lab.sum() < len(lab) else np.nan}
        rows.append(row)
        pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        if len(rows) % 25 == 0:
            df = pd.DataFrame(rows)
            print(f"{len(rows)}  top1 hit {df.attcat_top1_hit.mean():.3f} (chance {df.chance_top1.mean():.3f})  "
                  f"AUC {df.attcat_auc.mean():.3f}", flush=True)
    df = pd.DataFrame(rows)
    print("\nFINAL n=%d  predicted unfaithful %.3f" % (len(df), df.pred_unfaithful.mean()))
    for m in ["attcat", "attcat_abs"]:
        print(f"{m}: top-1 word is an edited word {df[m + '_top1_hit'].mean():.3f}  (chance {df.chance_top1.mean():.3f})  "
              f"mean AUC edited vs other words {df[m + '_auc'].mean():.3f}")


if __name__ == "__main__":
    main()
