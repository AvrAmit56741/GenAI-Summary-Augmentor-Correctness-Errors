"""Build the training files for the baseline, ablation and generalization runs of the verifier. No LLM calls.

Everything is derived from the files of ../4_verifier_retrain_sparse_errors (run its builder first) and from the
single corrupted claims of ../2_article_level_detector_RELEASED_041225.

  M1  mFACT only                 the Natural rows alone (the mFACT-He baseline at our Natural budget)
  A1  generic errors only        faithful + N one-claim negatives from the 9 generic families + Natural
  A1b as A1 cut to the number of negatives in A2b (its matched control)
  A2b as A2 without construct-state confusion (sensitivity; added 22 Dec before any ablation run)
  A2  morphological errors only  faithful + N one-claim negatives from the 11 Hebrew-specific families + Natural
  A3  both, same budget          faithful + N/2 generic + N/2 morphological + Natural
  S-<source>  leave one source out   train_R2 without every MAFAT row of that source
  F-<family>  leave one family out   train_R2 without every row whose error list contains that family
Each S-/F- run has a matching validation file with the same rows removed.

Run:  python build_ablation_generalization.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B4 = HERE.parent / "4_verifier_retrain_sparse_errors"
spec = importlib.util.spec_from_file_location("b4", B4 / "build_sparse_error_dataset.py"); b4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b4)
SEED = 13
GENERIC = ["entity_person_swap", "entity_location_swap", "entity_organization_swap", "entity_title_swap", "entity_event_swap",
           "entity_date_swap", "sentence_negation", "number_swap", "measure_unit_swap"]
MORPH = ["construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors", "specificity_shift_errors",
         "verb_tense_swap", "verb_gender_swap", "noun_gender_swap", "idiom_collocation_corruption",
         "morphological_connective_confusion", "directional_preposition_swap", "homographic_gender_errors"]
SOURCES = ["Knesset", "Weizmann", "Wikipedia", "Israel_Hayom"]
# fixed before any run: four Hebrew-specific families with the most held-out examples, and negation as a generic control
FAMILIES = ["construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors", "verb_tense_swap", "sentence_negation"]
MAX_NEGATION_SHARE = 0.15
fams = lambda s: [x.strip() for x in str(s).replace(";", ",").replace("|", ",").split(",") if x.strip()]


def group_negatives(claims, refs, banned, group):
    """Every reference summary with one corrupted claim whose families (at most three) all belong to the group."""
    c = claims[claims.doc_id.isin(refs) & ~claims.doc_id.isin(banned)].drop_duplicates(["doc_id", "original_claim", "hypothesis"])
    rows = []
    for r in c.itertuples():
        f = fams(r.error_types)
        if not f or len(f) > 3 or any(x not in group for x in f):
            continue
        art, ref, src = refs[r.doc_id]
        hyp = b4.splice(ref, [(r.original_claim, r.hypothesis)])
        if hyp is not None:
            rows.append(dict(premise=art, hypothesis=hyp, label="contradiction", doc_id=r.doc_id, source=src,
                             error_types=",".join(f), neg_type="single" if len(f) == 1 else f"k{len(f)}", original_hypothesis=ref))
    return pd.DataFrame(rows).drop_duplicates(["premise", "hypothesis"])


def main():
    tr, va, te = (pd.read_csv(b4.REL / f"{n}.csv") for n in ("train", "validation", "test"))
    ctr, bench = pd.read_csv(b4.CLM / "train_cleaned.csv"), pd.read_csv(b4.BENCH)
    r2, val = pd.read_csv(B4 / "train_R2.csv"), pd.read_csv(B4 / "validation_sparse.csv")
    held = set(te.premise.map(b4.key)) | set(bench.premise.map(b4.key))
    val_articles = set(va.premise.map(b4.key))
    refs = b4.references(tr)
    ban = {d for d, (a, _, _) in refs.items() if b4.key(a) in held | val_articles}
    ban |= set(tr[tr.source.notna() & tr.premise.map(b4.key).isin(held | val_articles)].doc_id)

    faithful, natural = r2[r2.neg_type == "faithful"], r2[r2.neg_type == "natural"]
    gen, mor = group_negatives(ctr, refs, ban, set(GENERIC)), group_negatives(ctr, refs, ban, set(MORPH))
    is_neg = gen.error_types.str.contains("sentence_negation")
    n = int(min(len(mor), (~is_neg).sum() / (1 - MAX_NEGATION_SHARE))) // 2 * 2   # same budget for all three arms
    g = pd.concat([gen[~is_neg].sample(n=n - int(MAX_NEGATION_SHARE * n), random_state=SEED),
                   gen[is_neg].sample(n=int(MAX_NEGATION_SHARE * n), random_state=SEED)])
    m = mor.sample(n=n, random_state=SEED)
    mix = pd.concat([g.sample(n=n // 2, random_state=SEED + 1), m.sample(n=n // 2, random_state=SEED + 1)])

    # Sensitivity arm: construct-state injections are often lexical substitutions (35%) or deletions (29%), not
    # morphological changes (paper/results/eval/injection_edit_kind.csv), so A2b repeats A2 without that family.
    mor_nc = mor[~mor.error_types.str.contains("construct_state_confusion")]
    m_nc = mor_nc.sample(n=min(n, len(mor_nc)), random_state=SEED)
    g_small = g.sample(n=len(m_nc), random_state=SEED + 2)   # A1b: generic arm cut to A2b's size, its matched control

    def finish(parts):
        d = pd.concat(parts, ignore_index=True).sample(frac=1, random_state=SEED).reset_index(drop=True)
        assert not (set(d.premise.map(b4.key)) & held), "a held-out article is in a training file"
        return d

    has = lambda d, f: d.error_types.astype(str).apply(lambda s: f in fams(s))
    files = {"train_M1_mfact_only.csv": finish([natural]), "validation_M1_mfact_only.csv": val[val.neg_type == "natural"],
             "train_A1_generic.csv": finish([faithful, g, natural]), "train_A2_morph.csv": finish([faithful, m, natural]),
             "train_A3_both.csv": finish([faithful, mix, natural]),
             "train_A2b_morph_no_construct.csv": finish([faithful, m_nc, natural]),
             "train_A1b_generic_matched.csv": finish([faithful, g_small, natural])}
    for s in SOURCES:
        files[f"train_S_{s}.csv"], files[f"validation_S_{s}.csv"] = finish([r2[r2.source != s]]), val[val.source != s]
    for f in FAMILIES:
        files[f"train_F_{f}.csv"], files[f"validation_F_{f}.csv"] = finish([r2[~has(r2, f)]]), val[~has(val, f)]

    test_pairs = set(zip(te.premise.map(b4.key), te.hypothesis.map(b4.norm))) | set(zip(bench.premise.map(b4.key), bench.hypothesis.map(b4.norm)))
    rep = [f"build_ablation_generalization.py, seed {SEED}",
           f"usable one-claim negatives: generic {len(gen)} ({int(is_neg.sum())} with negation), morphological {len(mor)}",
           f"ablation budget: {n} negatives per arm (negation capped at {MAX_NEGATION_SHARE:.0%} of the generic arm)",
           f"reference: train_R2.csv has {len(r2)} rows, validation_sparse.csv {len(val)}", ""]
    for name, d in files.items():
        d.to_csv(HERE / name, index=False)
        mm = d[d.neg_type != "natural"]
        pairs = set(zip(d.premise.map(b4.key), d.hypothesis.map(b4.norm)))
        line = f"== {name}: {len(d)} rows | {d.label.value_counts().to_dict()} | {d.neg_type.value_counts().to_dict()}"
        if len(mm):
            line += f" | MAFAT part {mm.label.eq('entailment').mean():.1%} faithful, sources {mm.source.value_counts().to_dict()}"
        rep += [line, f"   pairs also in the test split or the benchmark: {len(pairs & test_pairs) if name.startswith('train') else 'n/a (validation)'}"]
        if name.startswith("train_A"):
            x = d[d.label.eq("contradiction") & (d.neg_type != "natural")]
            rep.append(f"   negatives per family: {pd.Series([f for s in x.error_types for f in fams(s)]).value_counts().to_dict()}")
    (HERE / "build_report.txt").write_text("\n".join(rep) + "\n"); print("\n".join(rep))


if __name__ == "__main__":
    main()
