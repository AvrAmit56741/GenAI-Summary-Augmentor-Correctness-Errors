"""Build the training and validation files for retraining the binary verifier on sparse errors.

No LLM calls. Every row is assembled from existing files:
  1_binary_verifier_RELEASED_041225/{train,validation,test}.csv   released verifier data
  2_article_level_detector_RELEASED_041225/{train_cleaned,mafat_validation}.csv
      one corrupted claim per row, with its original claim, family and doc_id

New MAFAT negatives
  single         one corrupted claim spliced into the article's reference summary
  k2 / k3        two / three corrupted claims of different families spliced into one reference
  dense          sample of the released multi-family negatives
  wrong_article  a faithful summary paired with another article of the same source

Outputs (this folder): train_R1.csv, train_R2.csv, train_R3.csv, validation_sparse.csv,
  eval_sparse_heldout.csv, eval_sparse_all_validation_docs.csv (evaluation only), build_report.txt
  R0 = the released train.csv with a new seed (no new file)
  R1 = faithful + single + k2/k3 + dense + Natural            (no wrong-article rows)
  R2 = R1 + wrong_article                                      (the proposed model)
  R3 = faithful + single + Natural                             (single-error negatives only)

Run:  python build_sparse_error_dataset.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REL = HERE.parent / "1_binary_verifier_RELEASED_041225"
CLM = HERE.parent / "2_article_level_detector_RELEASED_041225"
BENCH = HERE.parents[1] / "train_datasets/Correctness/data/benchmark/combined.csv"
SEED = 13
N_SINGLE, N_K2, N_K3, N_DENSE, N_WRONG = 5000, 1000, 1000, 1500, 1000
V_SINGLE, V_K2, V_K3, V_WRONG = 300, 60, 60, 100
MAX_NEGATION_SHARE = 0.15  # sentence_negation is a third of the available single claims; cap it

norm = lambda x: re.sub(r"\s+", " ", str(x)).strip()
key = lambda a: norm(a)[:150]
single_family = lambda s: not re.search(r"[,;|]", str(s))


def splice(reference, claims):
    """Replace each (original, corrupted) claim in the reference; None unless every original occurs exactly once."""
    out = norm(reference)
    for orig, corr in claims:
        o = norm(orig)
        if not o or out.count(o) != 1 or norm(corr) == o:
            return None
        out = out.replace(o, norm(corr))
    return out


def references(df):
    """doc_id -> (article, reference summary): the original (not rewritten) faithful summary of each MAFAT article."""
    m = df[df.source.notna() & (df.label == "entailment") & df.method.isna()]
    return {d: (g.premise.iloc[0], g.hypothesis.iloc[0], g.source.iloc[0]) for d, g in m.groupby("doc_id")}


def build_spliced(claims, refs, n_single, n_k2, n_k3, rng, banned_docs):
    """single: one single-family claim. k2/k3: half are one claim carrying 2/3 families, half are 2/3 single-family
    claims of different families in the same reference. A claim may serve in a single row and in a combination."""
    c = claims[claims.doc_id.isin(refs) & ~claims.doc_id.isin(banned_docs)].copy()
    c = c.drop_duplicates(["doc_id", "original_claim", "hypothesis"])
    c["n_fam"] = c.error_types.astype(str).str.split(r"[,;|]").apply(len)
    c = c.sample(frac=1, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    rows = []

    def add(d, pairs, fams, kind):
        art, ref, src = refs[d]
        hyp = splice(ref, pairs)
        if hyp is None:
            return False
        rows.append(dict(premise=art, hypothesis=hyp, label="contradiction", doc_id=d, source=src,
                         error_types=fams, neg_type=kind, original_hypothesis=ref))
        return True

    one = c[c.n_fam == 1]
    taken = {}
    for r in one.itertuples():
        if len([x for x in rows if x["neg_type"] == "single"]) >= n_single and False:
            break
        cap = MAX_NEGATION_SHARE * n_single if r.error_types == "sentence_negation" else n_single
        if taken.get(r.error_types, 0) >= cap:
            continue
        if add(r.doc_id, [(r.original_claim, r.hypothesis)], r.error_types, "single"):
            taken[r.error_types] = taken.get(r.error_types, 0) + 1
    if sum(taken.values()) > n_single:  # trim evenly from the largest families
        df = pd.DataFrame(rows)
        while len(df) > n_single:
            big = df.error_types.value_counts().index[0]
            df = df.drop(df[df.error_types == big].index[0])
        rows[:] = df.to_dict("records")

    by_doc = {d: g for d, g in one.groupby("doc_id")}
    docs = list(by_doc)
    for k, n in ((2, n_k2), (3, n_k3)):
        made = 0
        for r in c[c.n_fam == k].itertuples():  # one claim with k families
            if made >= n // 2:
                break
            made += add(r.doc_id, [(r.original_claim, r.hypothesis)], r.error_types, f"k{k}")
        tries = 0
        while made < n and tries < n * 60:  # k single-family claims of different families
            tries += 1
            d = docs[int(rng.integers(len(docs)))]
            g = by_doc[d].sample(frac=1, random_state=int(rng.integers(1e9)))
            g = g.drop_duplicates("error_types").drop_duplicates("original_claim")
            if len(g) < k:
                continue
            pick = g.head(k)
            made += add(d, list(zip(pick.original_claim, pick.hypothesis)), ",".join(sorted(pick.error_types)), f"k{k}")
    return pd.DataFrame(rows).drop_duplicates(["premise", "hypothesis"])


def build_wrong_article(df, n, rng, banned_docs):
    """Faithful MAFAT summary + another article of the same source, labelled contradiction."""
    f = df[df.source.notna() & (df.label == "entailment") & ~df.doc_id.isin(banned_docs)]
    arts = df[df.source.notna() & ~df.doc_id.isin(banned_docs)].drop_duplicates("doc_id")[["doc_id", "premise", "source"]]
    by_src = {s: g.reset_index(drop=True) for s, g in arts.groupby("source")}
    rows = []
    for r in f.sample(n=min(n * 2, len(f)), random_state=int(rng.integers(1e9))).itertuples():
        g = by_src[r.source]
        if len(g) < 2:
            continue
        o = g.iloc[int(rng.integers(len(g)))]
        if o.doc_id == r.doc_id:
            continue
        rows.append(dict(premise=o.premise, hypothesis=r.hypothesis, label="contradiction", doc_id=o.doc_id,
                         source=r.source, error_types="wrong_article", neg_type="wrong_article",
                         original_hypothesis=np.nan, summary_doc_id=r.doc_id))
        if len(rows) >= n:
            break
    return pd.DataFrame(rows)


def tag_released(df):
    df = df.copy()
    mafat = df.source.notna()
    df["neg_type"] = np.where(~mafat, "natural", np.where(df.label == "entailment", "faithful", "dense"))
    return df


def main():
    rng = np.random.default_rng(SEED)
    tr, va, te = (pd.read_csv(REL / f"{n}.csv") for n in ("train", "validation", "test"))
    ctr, cva = pd.read_csv(CLM / "train_cleaned.csv"), pd.read_csv(CLM / "mafat_validation.csv")
    bench = pd.read_csv(BENCH)

    held_articles = set(te.premise.map(key)) | set(bench.premise.map(key))
    val_articles = set(va.premise.map(key))
    tr_refs, va_refs = references(tr), references(va)
    # articles that must not get new training rows: in validation, test or the benchmark
    ban_tr = {d for d, (a, _, _) in tr_refs.items() if key(a) in held_articles | val_articles}
    ban_tr |= set(tr[tr.source.notna() & tr.premise.map(key).isin(held_articles | val_articles)].doc_id)
    # validation articles that are also in test, the benchmark or train get no new validation rows
    ban_va = set(va[va.source.notna() & va.premise.map(key).isin(held_articles | set(tr.premise.map(key)))].doc_id)

    spl_tr = build_spliced(ctr, tr_refs, N_SINGLE, N_K2, N_K3, rng, ban_tr)
    wrong_tr = build_wrong_article(tr, N_WRONG, rng, ban_tr)
    # Validation articles are split: 40% feed validation_sparse (checkpoint selection), 60% are held out for
    # evaluation only, so no evaluation row is ever seen during checkpoint selection.
    vdocs = sorted(set(cva.doc_id) & set(va_refs) - ban_va)
    sel = set(np.random.default_rng(SEED + 1).choice(vdocs, size=int(0.4 * len(vdocs)), replace=False))
    ban_sel, ban_held = ban_va | (set(vdocs) - sel), ban_va | sel
    spl_va = build_spliced(cva, va_refs, V_SINGLE, V_K2, V_K3, rng, ban_sel)
    wrong_va = build_wrong_article(va, V_WRONG, rng, ban_sel)
    erng = np.random.default_rng(SEED + 2)
    big = 10 ** 6  # take every usable single-family claim, no negation cap

    def eval_file(banned):
        neg = build_spliced(cva, va_refs, big, 200, 200, erng, banned)
        pos = tag_released(va)
        pos = pos[(pos.neg_type == "faithful") & pos.doc_id.isin(set(neg.doc_id))]
        return pd.concat([pos, neg], ignore_index=True)
    eval_held, eval_all = eval_file(ban_held), eval_file(ban_va)

    rel = tag_released(tr)
    n_before = len(rel)
    rel = rel[~rel.premise.map(key).isin(held_articles)]  # released rows whose article is in the test split or the benchmark
    dropped_released = n_before - len(rel)
    faithful, natural = rel[rel.neg_type == "faithful"], rel[rel.neg_type == "natural"]
    dense = rel[rel.neg_type == "dense"].sample(n=N_DENSE, random_state=SEED)
    single = spl_tr[spl_tr.neg_type == "single"]

    def finish(parts):
        d = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
        assert not (set(d.premise.map(key)) & held_articles), "a held-out article is in a training file"
        return d

    files = {
        "train_R1.csv": finish([faithful, spl_tr, dense, natural]),
        "train_R2.csv": finish([faithful, spl_tr, dense, wrong_tr, natural]),
        "train_R3.csv": finish([faithful, single, natural]),
        "validation_sparse.csv": pd.concat([tag_released(va), spl_va, wrong_va], ignore_index=True),
        # evaluation only: sparse errors on the 60% of validation articles that feed no validation_sparse row
        "eval_sparse_heldout.csv": eval_held,
        # evaluation only: every usable single-error row of all validation articles (for the released model and
        # for leave-one-family-out runs, whose validation file drops the family)
        "eval_sparse_all_validation_docs.csv": eval_all,
    }
    assert not (set(eval_held.doc_id) & set(spl_va.doc_id)), "held-out evaluation article feeds validation_sparse"
    rep = [f"build_sparse_error_dataset.py, seed {SEED}",
           f"training articles excluded from new rows (also in validation, test or the benchmark): {len(ban_tr)}",
           f"validation articles excluded from new rows (also in train, test or the benchmark): {len(ban_va)}",
           f"released training rows dropped because their article is in the test split or the benchmark: {dropped_released}", ""]
    test_pairs = set(zip(te.premise.map(key), te.hypothesis.map(norm))) | set(zip(bench.premise.map(key), bench.hypothesis.map(norm)))
    for name, d in files.items():
        d.to_csv(HERE / name, index=False)
        m = d[d.neg_type != "natural"]
        pairs = set(zip(d.premise.map(key), d.hypothesis.map(norm)))
        rep += [f"== {name}: {len(d)} rows | labels {d.label.value_counts().to_dict()}",
                f"   by construction: {d.neg_type.value_counts().to_dict()}",
                f"   MAFAT part: {len(m)} rows, {m.label.eq('entailment').mean():.1%} faithful, {m.doc_id.nunique()} articles",
                f"   pairs also in the test split or the benchmark: {len(pairs & test_pairs)} | duplicate pairs: {int(d.duplicated(['premise', 'hypothesis']).sum())}"]
        s = d[d.neg_type == "single"]
        if len(s):
            rep += [f"   single-error rows per family: {s.error_types.value_counts().to_dict()}",
                    f"   single-error rows: {s.doc_id.nunique()} articles, median {s.groupby('doc_id').size().median():.0f} per article"]
        rep.append("")
    (HERE / "build_report.txt").write_text("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    main()
