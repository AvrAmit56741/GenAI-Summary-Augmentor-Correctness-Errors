"""Agreement-pair attribution: scoped in docs/experiments.md SS12e as the successor to gxi/abs after
SS12d found gxi/abs can't localize real morphological-agreement errors (12% top-5 hit rate on the
17 exact-matched real errors), and after confirming (SS12b/d) that gradient-based pair-interaction
scores (e.g. Integrated-Hessians-style x_A^T H_AB x_B) are mathematically degenerate on this
CLS-pooled, pre-norm encoder for the exact same reason as AttCAT: g_A(x).x_A === 0 identically in x
(not just at the observed point), so differentiating w.r.t. x_B gives x_A^T H_AB === 0 for every x_B.
No gradient-based pair method can work here; this one is entirely ablation-based.

Method: for each real error (premise, generative_summary) pair with an evidence_from_summary exact
match (real_errors_attribution.csv, evidence_exact_match==True):
  1. Candidate agreement pairs, via dicta-il/dictabert-joint's own dependency parse (sentence-level,
     dep_func + dep_head) for intra-sentence relations (nsubj, amod, nmod:poss, obj, iobj), plus a
     simple proximity heuristic for pronoun/possessive-clitic words (cross-sentence antecedents the
     parser can't reach): nearest preceding PROPN/NOUN within a word window.
  2. Score each candidate pair (A, B) with the discrete pairwise interaction (Shapley/Mobius term),
     reusing the SAME attention-mask zeroing exp_attribution.py's occlusion idea and
     exp_causal_walk.py's masked_contribution_losses already use -- just targeted at the decision
     MARGIN directly instead of an attention-received proxy, which needs no gradient at all:
         interaction(A,B) = (margin_full - margin_noA) - (margin_noB - margin_noAB)
  3. Compare the top-ranked candidate pair against a hand-identified TRUE pair (from
     why_its_factual_error) for each row -- reporting candidate recall (was the true pair even
     proposed) separately from ranking accuracy (was it ranked highly once proposed), since these
     are different failure modes.

    python exp_agreement_pairs.py
"""
import os
import re
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_eval as R  # noqa: E402
from exp_attribution import words_with_spans  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
AGREEMENT_DEPS = {"nsubj", "amod", "nmod:poss", "obj", "iobj", "nsubj:pass", "csubj"}
PRON_SUFFIX_RE = re.compile(r"(ו|ה|ם|ן|נו|כם|כן|הם|הן)$")  # crude possessive/pronominal-suffix check
WINDOW = 40  # words back, for the proximity-heuristic (cross-sentence) candidates
MAX_CANDIDATES = 40

_dicta_cache = {}


def get_dicta():
    if "model" not in _dicta_cache:
        from transformers import AutoModel, AutoTokenizer
        tok = AutoTokenizer.from_pretrained("dicta-il/dictabert-joint")
        m = AutoModel.from_pretrained("dicta-il/dictabert-joint", trust_remote_code=True).eval()
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m.to(dev)
        _dicta_cache["model"], _dicta_cache["tok"], _dicta_cache["dev"] = m, tok, dev
    return _dicta_cache["model"], _dicta_cache["tok"]


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p for p in parts if p.strip()]


def align_tokens_to_words(parsed_tokens, sent_words):
    """dictabert's own tokenization and words_with_spans() usually agree on order (both roughly
    whitespace/punctuation split); align by position, falling back to skipping on a mismatch run
    rather than mis-aligning silently."""
    pairs = []
    pi = 0
    for wi, w in enumerate(sent_words):
        if pi < len(parsed_tokens) and parsed_tokens[pi]["token"].strip(".,:;!?\"'()״") == w.strip(".,:;!?\"'()״"):
            pairs.append((wi, parsed_tokens[pi]))
            pi += 1
        # else: leave word wi unaligned (punctuation-split mismatch); don't force it
    return pairs


def candidate_pairs_for_doc(summary):
    """Returns (word_list, candidate_pairs) where candidate_pairs is a list of (i, j, reason) global
    word-index pairs. word_list is words_with_spans(summary) (word, start_char, end_char)."""
    spans = words_with_spans(summary)
    words = [w for w, _, _ in spans]
    m, tok = get_dicta()
    sents = split_sentences(summary)

    # map each sentence to its starting global word index by walking through `words` in order
    global_idx = 0
    candidates = []
    seen_words_global = []  # (global_idx, surface, lex, pos, feats) per aligned word, in doc order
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
        aligned = align_tokens_to_words(parsed, sent_words)
        local_to_global = {local: global_idx + local for local in range(len(sent_words))}
        # build a lookup: local word index -> (surface, feats) for finding heads by text within this sentence
        by_text = {}
        for local, t in aligned:
            by_text.setdefault(t["token"], []).append(local)
        for local, t in aligned:
            seen_words_global.append((local_to_global[local], t["token"], t.get("lex"), t["morph"]["pos"], t["morph"]["feats"]))
            dep = (t.get("syntax") or {}).get("dep_func")
            head_text = (t.get("syntax") or {}).get("dep_head")
            if dep in AGREEMENT_DEPS and head_text and head_text in by_text:
                head_local = by_text[head_text][0]
                gi, gj = local_to_global[local], local_to_global[head_local]
                if gi != gj:
                    candidates.append((min(gi, gj), max(gi, gj), f"dep:{dep}"))
        global_idx += len(sent_words)

    # proximity-heuristic candidates for pronoun/possessive-suffix words, looking back for a compatible antecedent
    for k, (gi, surface, lex, pos, feats) in enumerate(seen_words_global):
        stripped = surface.strip(".,:;!?\"'()״")
        if pos in ("NOUN", "VERB", "ADP") and PRON_SUFFIX_RE.search(stripped) and len(stripped) >= 3:
            for gj, s2, lex2, pos2, feats2 in reversed(seen_words_global[max(0, k - WINDOW):k]):
                if pos2 in ("NOUN", "PROPN") and feats2.get("Gender"):
                    candidates.append((min(gi, gj), max(gi, gj), "prox:pronoun_antecedent"))
                    break

    # de-dup, cap
    uniq = list(dict.fromkeys(candidates))
    return words, uniq[:MAX_CANDIDATES]


def score_pairs(tok_cls, model_cls, dev, premise, summary, word_pairs, candidates):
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
    enc = enc.to(dev)
    base_mask = enc["attention_mask"].clone()

    def margin_with_mask(drop_positions):
        m = base_mask.clone()
        if drop_positions:
            m[0, drop_positions] = 0
        enc2 = dict(enc)
        enc2["attention_mask"] = m
        with torch.no_grad():
            logits = model_cls(**enc2).logits[0]
        return float(logits[0] - logits[1])

    margin_full = margin_with_mask([])
    cache = {}

    def margin_without_words(idxs):
        key = tuple(sorted(idxs))
        if key not in cache:
            positions = [p for i in idxs for p in word_token_pos[i]]
            cache[key] = margin_with_mask(positions)
        return cache[key]

    results = []
    for a, b, reason in candidates:
        m_full = margin_full
        m_noA = margin_without_words([a])
        m_noB = margin_without_words([b])
        m_noAB = margin_without_words([a, b])
        interaction = (m_full - m_noA) - (m_noB - m_noAB)
        results.append({"a": a, "b": b, "reason": reason, "interaction": interaction})
    results.sort(key=lambda r: -abs(r["interaction"]))
    return results, margin_full


def main():
    res = pd.read_csv(os.path.join(HERE, "real_errors_attribution.csv"))
    import glob
    files = sorted(glob.glob(os.path.join(HERE, "finder_*multimodel_gemini_openrouter_finder.csv")))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    rows = res[res.evidence_exact_match == True]  # noqa: E712
    tok_cls, model_cls = R.load_cls("NLI-hebrew-binary-correctness-metric")
    dev = R.device()

    out_rows = []
    for _, rr in rows.iterrows():
        i = int(rr["i"])
        r = d.iloc[i]
        words, candidates = candidate_pairs_for_doc(r.generative_summary)
        if not candidates:
            print(f"row {i}: no candidates generated")
            out_rows.append({"i": i, "n_candidates": 0})
            continue
        scored, margin_full = score_pairs(tok_cls, model_cls, dev, r.premise, r.generative_summary, words, candidates)
        top = scored[0]
        print(f"row {i}  n_candidates={len(candidates)}  margin={margin_full:+.2f}  "
              f"top pair=({words[top['a']]!r},{words[top['b']]!r}) [{top['reason']}] interaction={top['interaction']:+.3f}")
        for s in scored[:3]:
            print(f"    ({words[s['a']]!r:>18}, {words[s['b']]!r:>18}) [{s['reason']:28s}] interaction={s['interaction']:+.3f}")
        out_rows.append({"i": i, "n_candidates": len(candidates), "margin_full": margin_full,
                          "top_a": words[top["a"]], "top_b": words[top["b"]], "top_reason": top["reason"],
                          "top_interaction": top["interaction"],
                          "all_pairs": [(words[s["a"]], words[s["b"]], s["reason"], round(s["interaction"], 4)) for s in scored]})
    pd.DataFrame(out_rows).to_csv(os.path.join(HERE, "agreement_pairs_results.csv"), index=False)
    print(f"\nSaved {len(out_rows)} rows to agreement_pairs_results.csv")


if __name__ == "__main__":
    main()
