"""Agreement-pair (multi-token) attribution: VALUE-ZEROING synergy score, replacing the
margin-based ablation interaction scored in SS12e/f/h.

Why: SS12h found the margin-based pairwise interaction score (4 masked forward passes, logit-margin
space) carries no ranking signal on top of excellent candidate recall (95.9% recall, 3.3% top-1,
indistinguishable from the ~2.7% implied chance rate at ~36.6 candidates/doc) -- SS12h's own
conclusion: the bottleneck is the SCORE, not the candidates ("not recommended as a further
iteration target without a fundamentally different scoring approach"). Separately, SS12j found that
switching from logit-margin space to CLS-REPRESENTATION-distance space (Value Zeroing) gives a much
stronger SINGLE-token signal than gxi/abs (94.7% vs 73.1% top-1, n=171). This script tests whether
the same representation-space signal, used as a pairwise SYNERGY score, also beats the margin-based
pairwise interaction at ranking agreement-pair candidates.

Candidate generation and ground-truth detection: IDENTICAL to exp_agreement_pairs_synthetic.py
(same structural GOLD-dependency-pair detection via dicta-il/dictabert-joint, same HYPOTHESIS-side
candidate_pairs_for_doc, same random_state=11 sampling order -- so this runs on the SAME n=121
instances as SS12h for a direct, apples-to-apples scoring-method comparison). Only the scoring
function changes.

Score: for candidate (A, B), zero each word's value vector (all heads, all layers, via the same
forward_hook as exp_value_zeroing.py) and measure cosine distance from the clean CLS representation:
    d(S) = 1 - cos(CLS_ablated(S), CLS_clean)   for S in {A}, {B}, {A,B}
    synergy(A,B) = d({A,B}) - d({A}) - d({B})
Ranked by |synergy|. A genuine agreement pair should show a superadditive representation shift when
ablated jointly (the two words jointly encode one piece of information neither carries alone);
independent/unrelated word pairs should be close to additive (synergy ~ 0).

    python exp_agreement_pairs_vz.py [N]   -> agreement_pairs_vz_results.csv
"""
import os
import sys

import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
import exp_agreement_pairs as AP  # noqa: E402
from exp_agreement_pairs_synthetic import parse_doc_pairs, diff_maps  # noqa: E402
from exp_attribution import words_with_spans  # noqa: E402
from exp_value_zeroing import install_value_zeroing_hooks  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "agreement_pairs_vz_results.csv")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
AP.AGREEMENT_DEPS.add("compound:smixut")
CHUNK = 8


def word_token_positions(tok_cls, premise, summary):
    enc = tok_cls(premise, summary, return_tensors="pt", truncation="only_first", max_length=3072,
                  return_offsets_mapping=True)
    seq = enc.sequence_ids(0)
    offsets = enc.pop("offset_mapping")[0].tolist()
    spans = words_with_spans(summary)
    word_token_pos = [[] for _ in spans]
    wi = 0
    for t, (sid, (a, b)) in enumerate(zip(seq, offsets)):
        if sid != 1 or a == b:
            continue
        while wi < len(spans) and spans[wi][2] <= a:
            wi += 1
        if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
            word_token_pos[wi].append(t)
    return enc, word_token_pos


def score_pairs_vz(tok_cls, model_cls, dev, premise, summary, candidates):
    enc, word_token_pos = word_token_positions(tok_cls, premise, summary)
    enc = enc.to(dev)
    L = enc["input_ids"].shape[1]

    with torch.no_grad():
        clean_out = model_cls.model(**enc)
        clean_cls = clean_out.last_hidden_state[0, 0, :].clone()
        full_logits = model_cls(**enc).logits[0]
        margin_full = float(full_logits[0] - full_logits[1])

    singles = sorted({a for a, b, _ in candidates} | {b for a, b, _ in candidates})
    pair_keys = list(dict.fromkeys(tuple(sorted((a, b))) for a, b, _ in candidates))
    targets = [("single", i) for i in singles] + [("pair", k) for k in pair_keys]

    dist = {}
    for c0 in range(0, len(targets), CHUNK):
        chunk = targets[c0:c0 + CHUNK]
        b = len(chunk)
        batch_enc = {k: v.repeat(b, 1) for k, v in enc.items()}
        zero_mask = torch.zeros(b, L, dtype=torch.bool, device=dev)
        for bi, (kind, key) in enumerate(chunk):
            idxs = [key] if kind == "single" else list(key)
            positions = [p for i in idxs for p in word_token_pos[i]]
            zero_mask[bi, positions] = True
        handles = install_value_zeroing_hooks(model_cls, zero_mask)
        try:
            with torch.no_grad():
                ablated_out = model_cls.model(**batch_enc)
        finally:
            for h in handles:
                h.remove()
        ablated_cls = ablated_out.last_hidden_state[:, 0, :]
        cos = F.cosine_similarity(ablated_cls, clean_cls.unsqueeze(0).expand_as(ablated_cls), dim=-1)
        d = (1.0 - cos).detach().float().cpu().numpy()
        for (kind, key), dv in zip(chunk, d):
            dist[(kind, key)] = float(dv)
        del batch_enc, ablated_out, ablated_cls, cos

    results = []
    for a, b, reason in candidates:
        key = tuple(sorted((a, b)))
        dA, dB, dAB = dist[("single", a)], dist[("single", b)], dist[("pair", key)]
        synergy = dAB - dA - dB
        results.append({"a": a, "b": b, "reason": reason, "synergy": synergy, "dA": dA, "dB": dB, "dAB": dAB})
    results.sort(key=lambda r: -abs(r["synergy"]))
    return results, margin_full


def main():
    d = R.load_bench()
    mafat = d[d.part == "MAFAT-Aug"]
    gold = mafat[(mafat.y == 1) & mafat.method.isna()].drop_duplicates("doc_id").set_index("doc_id").hypothesis
    neg = mafat[(mafat.y == 0) & mafat.doc_id.isin(gold.index)].sample(frac=1, random_state=11)

    tok_cls, model_cls = R.load_cls("NLI-hebrew-binary-correctness-metric")
    dev = R.device()

    rows = pd.read_csv(OUT).to_dict("records") if os.path.exists(OUT) and os.environ.get("RESUME") else []
    done_uids = {x["uid"] for x in rows}
    n_docs_scanned, n_instances_found = 0, len(rows)

    for r in neg.itertuples():
        if n_instances_found >= N:
            break
        if r.uid in done_uids:
            continue
        n_docs_scanned += 1
        gold_text, hyp_text = gold[r.doc_id], r.hypothesis
        gw = [w for w, _, _ in words_with_spans(gold_text)]
        hw = [w for w, _, _ in words_with_spans(hyp_text)]
        if len(gw) < 5 or len(hw) < 5:
            continue
        edited, unchanged = diff_maps(gw, hw)
        if not edited:
            continue
        gold_pairs = parse_doc_pairs(gold_text)
        if not gold_pairs:
            continue

        instances = []
        for gi, gj, dep in gold_pairs:
            a_edited, b_edited = gi in edited, gj in edited
            a_unch, b_unch = gi in unchanged, gj in unchanged
            if a_edited and b_unch and not b_edited:
                instances.append((edited[gi], unchanged[gj], dep, "A"))
            elif b_edited and a_unch and not a_edited:
                instances.append((edited[gj], unchanged[gi], dep, "B"))
        if not instances:
            continue

        try:
            words, candidates = AP.candidate_pairs_for_doc(hyp_text)
        except Exception as e:
            print(f"uid={r.uid}: candidate generation failed ({e})")
            continue
        if not candidates:
            continue
        try:
            scored, margin_full = score_pairs_vz(tok_cls, model_cls, dev, r.premise, hyp_text, candidates)
        except Exception as e:
            print(f"uid={r.uid}: scoring failed ({e})")
            continue

        cand_set = {tuple(sorted((c["a"], c["b"]))) for c in scored}
        rank_by_pair = {tuple(sorted((s["a"], s["b"]))): rank for rank, s in enumerate(scored)}

        for edited_hyp_idx, partner_hyp_idx, dep, side in instances:
            key = tuple(sorted((edited_hyp_idx, partner_hyp_idx)))
            recall = key in cand_set
            rank = rank_by_pair.get(key)
            row = {
                "uid": r.uid, "error_types": r.error_types, "dep": dep, "side": side,
                "n_words": len(words), "n_candidates": len(candidates), "margin_full": margin_full,
                "pred_unfaithful": bool(margin_full > 0),
                "edited_word": words[edited_hyp_idx], "partner_word": words[partner_hyp_idx],
                "candidate_recall": recall, "rank_if_recalled": rank,
                "top1_hit": bool(recall and rank == 0),
            }
            rows.append(row)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            n_instances_found += 1
        print(f"uid={r.uid}  docs_scanned={n_docs_scanned}  instances_so_far={n_instances_found}  "
              f"(+{len(instances)} this doc)", flush=True)

    df = pd.DataFrame(rows)
    if len(df):
        print(f"\nFINAL: {len(df)} instances from {n_docs_scanned} documents scanned")
        print(f"By dep type:\n{df.dep.value_counts()}")
        print(f"Candidate recall: {df.candidate_recall.mean():.3f}")
        print(f"Top-1 hit (unconditional): {df.top1_hit.mean():.3f}")
        if df.candidate_recall.sum():
            print(f"Top-1 hit | recalled: {df[df.candidate_recall].top1_hit.mean():.3f}  "
                  f"(n={int(df.candidate_recall.sum())})")
    else:
        print("\nNo usable instances found.")


if __name__ == "__main__":
    main()
