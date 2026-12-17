"""Agreement-pair (multi-token) attribution, redone systematically on the SYNTHETIC MAFAT-Aug
benchmark instead of the n=17 real-error sample in exp_agreement_pairs.py.

Why: the real-data version (docs/experiments.md SS12e/f) found 1/17 hits, bottlenecked by
candidate-recall failures (pro-drop, cross-sentence coreference), and was capped at n=17 by how few
real errors with hand-labeled ground truth exist at all. The synthetic benchmark has no such
sample-size ceiling and has EXACT ground truth from the gold-vs-hypothesis word diff, not hand
labels, so this is the chance to run the same method at real scale with zero labeling noise.

Ground-truth pair detection (fully structural, no reliance on the free-text error_types column):
  1. Parse the GOLD summary with dicta-il/dictabert-joint (same model/alignment logic as
     exp_agreement_pairs.py's candidate_pairs_for_doc) to get every dependency relation in
     {nsubj, amod, nmod:poss, obj, iobj, nsubj:pass, csubj, compound:smixut} as an undirected
     (word_i, word_j) pair -- this includes BOTH agreement pairs (subject-verb gender/number
     agreement) and construct-state pairs (compound:smixut, Hebrew smixut).
     NOTE: compound:smixut is NOT in exp_agreement_pairs.py's AGREEMENT_DEPS set -- that look-alike
     bug means the real-data experiment could never have proposed a construct-state candidate even
     where one existed. Patched here (AGREEMENT_DEPS.add("compound:smixut")) before reusing that
     module's candidate generator, so the HYPOTHESIS-side candidate proposals benefit from the fix
     too.
  2. Word-level diff (gold vs hypothesis, difflib) gives, for every GOLD dependency pair, whether
     exactly one side was edited (a single-word "replace" block) while the other side is unchanged
     (an "equal" block). If so, this is a genuine, structurally-verified agreement-pair-shaped edit:
     edited_hyp_idx = the hypothesis-side index of the replaced word, partner_hyp_idx = the
     hypothesis-side index of the unchanged partner (via the diff's equal-block offset).
     Deletions (construct-state's "preferred" error mechanism per the generation prompt) are
     EXCLUDED here on purpose: a deleted word has no hypothesis-side token for an attribution method
     to rank at all, so this experiment is structurally inapplicable to deletion-type construct-state
     errors -- a real methodological boundary, reported as such, not a bug to route around.
  3. For each detected instance, generate candidates on the HYPOTHESIS text and score them exactly as
     exp_agreement_pairs.py does (ablation-based pairwise interaction, no gradient -- ARE the same
     math failure as AttCAT would hit a gradient-based pair score, so this sidesteps it):
         interaction(A,B) = (margin_full - margin_noA) - (margin_noB - margin_noAB)
     Reporting candidate recall (was the true pair proposed at all) and top-1 ranking accuracy
     (was it ranked first among proposed candidates), same two metrics as the real-data study, for
     direct comparability.

    python exp_agreement_pairs_synthetic.py [N]   -> agreement_pairs_synthetic_results.csv
"""
import difflib
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
import exp_agreement_pairs as AP  # noqa: E402
from exp_attribution import words_with_spans  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "agreement_pairs_synthetic_results.csv")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150

DETECT_DEPS = {"nsubj", "amod", "nmod:poss", "obj", "iobj", "nsubj:pass", "csubj", "compound:smixut"}
AP.AGREEMENT_DEPS.add("compound:smixut")  # fix: missing from the real-data script's candidate generator


def parse_doc_pairs(text):
    """Mirrors exp_agreement_pairs.candidate_pairs_for_doc's own sentence-parsing + head-text
    alignment exactly (same model, same by_text head resolution), but returns EVERY DETECT_DEPS
    relation as an undirected (global_i, global_j, dep_func) pair -- the ground-truth side, not the
    candidate-generation side."""
    m, tok = AP.get_dicta()
    sents = AP.split_sentences(text)
    global_idx = 0
    pairs = []
    import torch
    for sent in sents:
        sent_words = re.findall(r"\S+", sent)
        if not sent_words:
            continue
        with torch.no_grad():
            try:
                r = m.predict([sent], tok, output_style="json")
            except Exception:
                global_idx += len(sent_words)
                continue
        parsed = r[0]["tokens"]
        aligned = AP.align_tokens_to_words(parsed, sent_words)
        local_to_global = {local: global_idx + local for local in range(len(sent_words))}
        by_text = {}
        for local, t in aligned:
            by_text.setdefault(t["token"], []).append(local)
        for local, t in aligned:
            dep = (t.get("syntax") or {}).get("dep_func")
            head_text = (t.get("syntax") or {}).get("dep_head")
            if dep in DETECT_DEPS and head_text and head_text in by_text:
                head_local = by_text[head_text][0]
                gi, gj = local_to_global[local], local_to_global[head_local]
                if gi != gj:
                    pairs.append((min(gi, gj), max(gi, gj), dep))
        global_idx += len(sent_words)
    return list(dict.fromkeys(pairs))


def diff_maps(gold_words, hyp_words):
    """Returns (edited_gold_idx -> hyp_idx_of_replacement [only for 1-word<->1-word replace blocks],
    unchanged_gold_idx -> hyp_idx)."""
    sm = difflib.SequenceMatcher(None, gold_words, hyp_words, autojunk=False)
    edited, unchanged = {}, {}
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for o in range(i2 - i1):
                unchanged[i1 + o] = j1 + o
        elif tag == "replace" and (i2 - i1) == 1 and (j2 - j1) == 1:
            edited[i1] = j1
        # inserts/deletes/multi-word replaces: not usable (no clean 1:1 gold<->hyp word to anchor on)
    return edited, unchanged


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
            scored, margin_full = AP.score_pairs(tok_cls, model_cls, dev, r.premise, hyp_text, words, candidates)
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
            print(f"Top-1 hit | recalled: {df[df.candidate_recall].top1_hit.mean():.3f}  (n={int(df.candidate_recall.sum())})")
    else:
        print("\nNo usable instances found.")


if __name__ == "__main__":
    main()
