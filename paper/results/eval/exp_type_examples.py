import sys, os, json, difflib
sys.path.insert(0, '.')
import numpy as np
import torch
import run_eval as R
from exp_attribution import edited_word_idx, words_with_spans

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

d = R.load_bench()
mafat = d[d.part == "MAFAT-Aug"]
gold = mafat[(mafat.y == 1) & mafat.method.isna()].drop_duplicates("doc_id").set_index("doc_id").hypothesis
tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
dev = R.device()
emb_layer = model.model.encoder
captured = {}
def hook(_, __, out):
    out.retain_grad()
    captured["emb"] = out
emb_layer.register_forward_hook(hook)

results = {}
seen_uids = set()
for typ, uid in TYPE_UIDS.items():
    if uid in seen_uids:
        results[typ] = {"dup_of": uid}
        continue
    seen_uids.add(uid)
    r = mafat[mafat.uid == uid].iloc[0]
    edited, n_words = edited_word_idx(gold[r.doc_id], r.hypothesis)
    enc = tok(r.premise, r.hypothesis, return_tensors="pt", truncation="only_first", max_length=3072,
              return_offsets_mapping=True)
    seq = enc.sequence_ids(0)
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = enc.to(dev)
    model.zero_grad()
    logits = model(**enc).logits[0]
    margin = logits[0] - logits[1]
    margin.backward()
    e = captured["emb"]
    gxi = (e.grad[0] * e[0]).sum(-1).detach().float().cpu().numpy()

    spans = words_with_spans(r.hypothesis)
    words = [w for w, _, _ in spans]
    word_abs = np.full(len(spans), -np.inf)
    wi = 0
    for t, (sid, (a, b)) in enumerate(zip(seq, offsets)):
        if sid != 1 or a == b:
            continue
        while wi < len(spans) and spans[wi][2] <= a:
            wi += 1
        if wi < len(spans) and spans[wi][1] <= a < spans[wi][2]:
            word_abs[wi] = max(word_abs[wi], abs(gxi[t]))
    ok = np.isfinite(word_abs)
    idxs = np.arange(len(spans))[ok]
    order = np.argsort(-word_abs[ok])
    top5 = [(words[idxs[j]], int(idxs[j]), float(word_abs[idxs[j]]), int(idxs[j]) in edited) for j in order[:5]]
    results[typ] = {
        "uid": uid, "error_types": r.error_types, "margin": float(margin.item()),
        "pred_unfaithful": bool(margin.item() > 0),
        "gold": gold[r.doc_id], "hypothesis": r.hypothesis,
        "edited_words": [words[i] for i in sorted(edited)],
        "top5": top5,
    }
    print(f"done: {typ} (uid={uid})", flush=True)

with open("/tmp/type_examples_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
print("ALL DONE")
