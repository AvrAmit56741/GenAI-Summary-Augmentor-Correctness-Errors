"""Second design of the retraining data (23 Dec): summaries with ONE TO FOUR errors in equal numbers.

Why a second design: the first files (../4_verifier_retrain_sparse_errors) had 68% one-error rows among the sparse
negatives and no four-error rows, and the models trained on them did not learn (see
experiments/verifier_retrain_sparse_errors/README.md). Real erroneous summaries carry a median of two errors.

No LLM calls. Sources are the same as in the first design:
  1_binary_verifier_RELEASED_041225/{train,validation,test}.csv
  2_article_level_detector_RELEASED_041225/{train_cleaned,mafat_validation}.csv  (one corrupted claim per row)

An "error" here is one corrupted claim of one error family. A k-error summary is the article's reference summary with
k different claims replaced by their corrupted versions (k = 1, 2, 3, 4). Every such row keeps its reference in
`original_hypothesis`, and that reference is a faithful row of the same file, so each negative has its own positive.

Outputs (this folder)
  train_B1.csv              faithful + k1..k4 (equal) + dense + Natural              <- main run
  train_B2.csv              B1 + wrong-article rows                                    <- only after B1 passes
  train_A1_generic.csv      faithful + k1..k4 from generic families only + Natural    <- ablation arms, equal size,
  train_A2_morph.csv        the same from Hebrew-specific families only                  no dense rows (dense rows
  train_A3_both.csv         the same from both kinds                                      mix all families)
  validation_pairs.csv      checkpoint selection: k1..k4 pairs on 40% of the validation articles, with a sample of
                            dense and Natural validation rows
  eval_balanced_heldout.csv evaluation only: k1..k4 on the other 60% of the validation articles (the same articles
                            as ../4_verifier_retrain_sparse_errors/eval_sparse_heldout.csv)
  build_report.txt

Run:  python build_balanced_error_dataset.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "4_verifier_retrain_sparse_errors"))
import build_sparse_error_dataset as B  # noqa: E402  (splice, references, wrong-article rows, paths)

SEED = 13
KS = (1, 2, 3, 4)
N_PER_K, N_DENSE, N_WRONG = 1000, 1500, 1000        # B1/B2
N_PER_K_ARM = 500                                   # ablation arms
V_PER_K, V_DENSE, V_NATURAL = 100, 200, 300          # validation_pairs
E_PER_K = 200                                       # eval: k2..k4 (k1 takes every usable claim)
MAX_NEGATION_SHARE = 0.15
MORPH = {"construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors", "specificity_shift_errors",
         "verb_tense_swap", "verb_gender_swap", "noun_gender_swap", "idiom_collocation_corruption",
         "morphological_connective_confusion", "directional_preposition_swap", "homographic_gender_errors"}


def usable_claims(claims, refs, banned_docs):
    """One-family corrupted claims whose original occurs exactly once in the article's reference summary."""
    c = claims[claims.doc_id.isin(refs) & ~claims.doc_id.isin(banned_docs)].drop_duplicates(["doc_id", "original_claim", "hypothesis"])
    c = c[c.error_types.map(B.single_family)]
    ok = [B.splice(refs[d][1], [(o, h)]) is not None for d, o, h in zip(c.doc_id, c.original_claim, c.hypothesis)]
    return c[ok].reset_index(drop=True)


def cap_negation(pool, rng, share=MAX_NEGATION_SHARE):
    neg = pool[pool.error_types == "sentence_negation"]
    other = pool[pool.error_types != "sentence_negation"]
    keep = int(share / (1 - share) * len(other))
    if len(neg) > keep:
        neg = neg.sample(n=keep, random_state=int(rng.integers(1e9)))
    return pd.concat([other, neg]).sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)


def build_k(pool, refs, n_per_k, rng, take_all_k1=False):
    """n_per_k rows for each k. k=1: claims drawn without replacement. k>=2: an article is drawn, then k of its
    claims with different originals; the same claim can serve in several rows."""
    rows, seen = [], set()

    def add(d, picks, k):
        art, ref, src = refs[d]
        hyp = B.splice(ref, list(zip(picks.original_claim, picks.hypothesis)))
        if hyp is None or hyp in seen:
            return False
        seen.add(hyp)
        rows.append(dict(premise=art, hypothesis=hyp, label="contradiction", doc_id=d, source=src,
                         error_types=",".join(sorted(picks.error_types)), neg_type=f"k{k}", original_hypothesis=B.norm(ref), n_errors=k))
        return True

    made = 0
    for i in range(len(pool)):
        if made >= n_per_k and not take_all_k1:
            break
        made += add(pool.doc_id[i], pool.iloc[[i]], 1)
    by_doc = {d: g.drop_duplicates("original_claim") for d, g in pool.groupby("doc_id")}
    for k in KS[1:]:
        docs = [d for d, g in by_doc.items() if len(g) >= k]
        made = tries = 0
        while docs and made < n_per_k and tries < n_per_k * 80:
            tries += 1
            d = docs[int(rng.integers(len(docs)))]
            made += add(d, by_doc[d].sample(n=k, random_state=int(rng.integers(1e9))), k)
    return pd.DataFrame(rows)


def with_norm_refs(df):
    """Reference rows are stored with normalised whitespace, so a negative's original_hypothesis matches one exactly."""
    df = df.copy()
    ref = df.source.notna() & (df.label == "entailment") & df.method.isna()
    df.loc[ref, "hypothesis"] = df.loc[ref, "hypothesis"].map(B.norm)
    return df


def main():
    rng = np.random.default_rng(SEED)
    tr, va, te = (pd.read_csv(B.REL / f"{n}.csv") for n in ("train", "validation", "test"))
    ctr, cva = pd.read_csv(B.CLM / "train_cleaned.csv"), pd.read_csv(B.CLM / "mafat_validation.csv")
    bench = pd.read_csv(B.BENCH)
    key, norm = B.key, B.norm
    # --- the same exclusions and the same split of the validation articles as the first design
    held_articles = set(te.premise.map(key)) | set(bench.premise.map(key))
    # Articles of the real erroneous LLM summaries (paper/results/eval/real_error_summaries.csv) are an evaluation set
    # too: 74 of them (59 by exact text) are training articles of the released verifier. Keep them out of every file built here, so the
    # share of real erroneous summaries a new model flags is measured on articles it has never seen (added 23 Dec).
    real_file = HERE.parents[2] / "paper" / "results" / "eval" / "real_error_summaries.csv"
    assert real_file.exists(), f"missing {real_file}: build it with paper/results/eval/build_real_error_summaries.py"
    real_articles = set(pd.read_csv(real_file).premise.map(key))
    held_articles |= real_articles
    val_articles = set(va.premise.map(key))
    tr_refs, va_refs = B.references(tr), B.references(va)
    ban_tr = {d for d, (a, _, _) in tr_refs.items() if key(a) in held_articles | val_articles}
    ban_tr |= set(tr[tr.source.notna() & tr.premise.map(key).isin(held_articles | val_articles)].doc_id)
    ban_va = set(va[va.source.notna() & va.premise.map(key).isin(held_articles | set(tr.premise.map(key)))].doc_id)
    vdocs = sorted(set(cva.doc_id) & set(va_refs) - ban_va)
    sel = set(np.random.default_rng(SEED + 1).choice(vdocs, size=int(0.4 * len(vdocs)), replace=False))
    ban_sel, ban_held = ban_va | (set(vdocs) - sel), ban_va | sel

    rel = with_norm_refs(B.tag_released(tr))
    rel = rel[~rel.premise.map(key).isin(held_articles)]
    faithful, natural = rel[rel.neg_type == "faithful"], rel[rel.neg_type == "natural"]
    dense = rel[rel.neg_type == "dense"].sample(n=N_DENSE, random_state=SEED)
    wrong = B.build_wrong_article(tr, N_WRONG, rng, ban_tr)

    pool_all = usable_claims(ctr, tr_refs, ban_tr)
    is_morph = pool_all.error_types.isin(MORPH)
    pools = {"all": cap_negation(pool_all, rng), "generic": cap_negation(pool_all[~is_morph], rng), "morph": pool_all[is_morph].sample(frac=1, random_state=SEED).reset_index(drop=True)}
    sparse = build_k(pools["all"], tr_refs, N_PER_K, rng)
    half = pd.concat([pools["generic"].iloc[:len(pools["morph"])], pools["morph"]]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    arms = {"A1_generic": build_k(pools["generic"], tr_refs, N_PER_K_ARM, rng), "A2_morph": build_k(pools["morph"], tr_refs, N_PER_K_ARM, rng),
            "A3_both": build_k(half, tr_refs, N_PER_K_ARM, rng)}
    n_arm = {k: min(int((a.n_errors == k).sum()) for a in arms.values()) for k in KS}        # equal size per k in every arm
    arms = {n: pd.concat([a[a.n_errors == k].head(n_arm[k]) for k in KS]) for n, a in arms.items()}

    def finish(parts):
        d = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
        assert not (set(d.premise.map(key)) & held_articles), "a held-out article is in a training file"
        return d

    vat = with_norm_refs(B.tag_released(va))
    vpool = cap_negation(usable_claims(cva, va_refs, ban_sel), rng)
    vneg = build_k(vpool, va_refs, V_PER_K, rng)
    vfaith = vat[(vat.neg_type == "faithful") & vat.doc_id.isin(set(vneg.doc_id))]
    erng = np.random.default_rng(SEED + 2)
    eneg = build_k(usable_claims(cva, va_refs, ban_held).sample(frac=1, random_state=SEED).reset_index(drop=True), va_refs, E_PER_K, erng, take_all_k1=True)
    efaith = vat[(vat.neg_type == "faithful") & vat.doc_id.isin(set(eneg.doc_id))]
    assert not (set(eneg.doc_id) & set(vneg.doc_id)), "an evaluation article feeds checkpoint selection"
    # dense and Natural validation rows: never on an article of the held-out file, of a training file or of the real errors
    taken = set(efaith.premise.map(key)) | set(eneg.premise.map(key)) | set(rel.premise.map(key)) | held_articles
    vfree = vat[~vat.premise.map(key).isin(taken)]
    vrest = pd.concat([vfree[vfree.neg_type == "dense"].sample(n=V_DENSE, random_state=SEED), vfree[vfree.neg_type == "natural"].sample(n=V_NATURAL, random_state=SEED)])
    vfaith, vneg = vfaith[~vfaith.premise.map(key).isin(set(rel.premise.map(key)))], vneg[~vneg.premise.map(key).isin(set(rel.premise.map(key)))]

    files = {"train_B1.csv": finish([faithful, sparse, dense, natural]),
             "train_B2.csv": finish([faithful, sparse, dense, wrong, natural]),
             **{f"train_{n}.csv": finish([faithful, a, natural]) for n, a in arms.items()},
             "validation_pairs.csv": pd.concat([vfaith, vneg, vrest], ignore_index=True),
             "eval_balanced_heldout.csv": pd.concat([efaith, eneg], ignore_index=True)}
    rep = [f"build_balanced_error_dataset.py, seed {SEED}",
           f"usable one-family claims on training articles: {len(pool_all)} ({pool_all.doc_id.nunique()} articles); generic {int((~is_morph).sum())}, Hebrew-specific {int(is_morph.sum())}",
           f"ablation arms: rows per number of errors {n_arm} (equal in the three arms)", ""]
    test_pairs = set(zip(te.premise.map(key), te.hypothesis.map(norm))) | set(zip(bench.premise.map(key), bench.hypothesis.map(norm)))
    for name, d in files.items():
        d.to_csv(HERE / name, index=False)
        m = d[d.neg_type != "natural"]; s = d[d.neg_type.isin([f"k{k}" for k in KS])]
        f = d[(d.label == "entailment") & d.source.notna()]
        has_orig = pd.Series(list(zip(s.doc_id, s.original_hypothesis))).isin(set(zip(f.doc_id, f.hypothesis))).mean() if len(s) else float("nan")
        pairs = set(zip(d.premise.map(key), d.hypothesis.map(norm)))
        rep += [f"== {name}: {len(d)} rows | labels {d.label.value_counts().to_dict()}",
                f"   by construction: {d.neg_type.value_counts().to_dict()}",
                f"   Hebrew-article part: {len(m)} rows, {m.label.eq('entailment').mean():.1%} faithful, {m.doc_id.nunique()} articles; sparse negatives on {s.doc_id.nunique()} articles",
                f"   sparse negatives whose own reference is a faithful row of this file: {has_orig:.1%}",
                f"   pairs also in the test split or the benchmark: {len(pairs & test_pairs)} | duplicate pairs: {int(d.duplicated(['premise', 'hypothesis']).sum())}",
                f"   one-error rows per family: {d[d.neg_type == 'k1'].error_types.value_counts().to_dict()}", ""]
    (HERE / "build_report.txt").write_text("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
