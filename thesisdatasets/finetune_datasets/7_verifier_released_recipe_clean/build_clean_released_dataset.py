"""Dataset 7: the released verifier's training data without any article that is used for evaluation.

    python build_clean_released_dataset.py       (from anywhere; needs pandas)

Reads   1_binary_verifier_RELEASED_041225/{train,validation,test}.csv
Removes from train and validation every row whose article (exact premise text, whitespace-normalised) appears in:
  - the 333 real erroneous summaries          (paper/results/eval/real_error_summaries.csv)
  - the 4,024-pair benchmark                  (run_eval.load_bench)
  - the released test split                   (1_binary_verifier_RELEASED_041225/test.csv)
  - the held-out pairs of dataset 6            (the common evaluation reads that file)
and removes from validation every article that is still in train. Articles of dataset 6's validation pairs are
removed from train only: they are selection data there too, so they may stay in this validation file.
Writes  train_CJ.csv            joint: Hebrew-article rows + translated mFACT rows (the released mix)
        train_CI.csv            Hebrew-article rows only   (rows with a `source`)
        train_CN.csv            translated mFACT rows only (rows without a `source`)
        validation_CJ.csv / validation_CI.csv / validation_CN.csv     the matching validation rows
        build_report.txt
Row order of the released file is kept, so the only difference from the released training file is the removed rows.
"""
import os, sys, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); FD = os.path.join(HERE, ".."); REPO = os.path.join(FD, "..", "..")
EV = os.path.join(REPO, "paper", "results", "eval"); sys.path.insert(0, EV)
R = os.path.join(FD, "1_binary_verifier_RELEASED_041225"); D6 = os.path.join(FD, "6_verifier_retrain_balanced_errors")
norm = lambda s: " ".join(str(s).split())
tr, va, te = (pd.read_csv(os.path.join(R, f + ".csv")) for f in ("train", "validation", "test"))
for d in (tr, va, te): d["_a"] = d.premise.map(norm)
real_f = os.path.join(EV, "real_error_summaries.csv"); assert os.path.exists(real_f), "build paper/results/eval/real_error_summaries.csv first (build_real_error_summaries.py)"
cwd = os.getcwd(); os.chdir(EV)
from run_eval import load_bench
bench = load_bench(); os.chdir(cwd)
sets = {"real erroneous summaries": set(pd.read_csv(real_f).premise.map(norm)),
        "benchmark, Injected part": set(bench[bench.part == "MAFAT-Aug"].premise.map(norm)),
        "benchmark, Natural part": set(bench[bench.part != "MAFAT-Aug"].premise.map(norm)),
        "released test split": set(te._a),
        "dataset 6 held-out pairs": set(pd.read_csv(os.path.join(D6, "eval_balanced_heldout.csv")).premise.map(norm)),
        "dataset 6 validation pairs": set(pd.read_csv(os.path.join(D6, "validation_pairs.csv")).premise.map(norm))}
banned = set().union(*sets.values()); rep = ["Dataset 7 build report", ""]
def say(s): rep.append(s); print(s)
say(f"released train {len(tr)} rows / {tr._a.nunique()} articles; validation {len(va)} / {va._a.nunique()}")
for n, s in sets.items():
    say(f"  removed because of {n}: train {int(tr._a.isin(s).sum())} rows / {tr[tr._a.isin(s)]._a.nunique()} articles; validation {int(va._a.isin(s).sum())} rows / {va[va._a.isin(s)]._a.nunique()} articles")
trc = tr[~tr._a.isin(banned)]; vac = va[~va._a.isin(banned - sets["dataset 6 validation pairs"])]
both = set(trc._a) & set(vac._a); say(f"  validation rows on articles still in train: {int(vac._a.isin(both).sum())} rows / {len(both)} articles (removed from validation)")
vac = vac[~vac._a.isin(both)]
heb = lambda d: d.source.notna()
out = {"train_CJ": trc, "train_CI": trc[heb(trc)], "train_CN": trc[~heb(trc)], "validation_CJ": vac, "validation_CI": vac[heb(vac)], "validation_CN": vac[~heb(vac)]}
say("")
for n, d in out.items():
    assert not (set(d._a) & (banned - sets["dataset 6 validation pairs"])) and len(d) and d.label.nunique() == 2, n
    if n.startswith("train"): assert not (set(d._a) & banned), n
    d.drop(columns="_a").to_csv(os.path.join(HERE, n + ".csv"), index=False)
    say(f"{n}.csv: {len(d)} rows, {d._a.nunique()} articles, labels {d.label.value_counts().to_dict()}, Hebrew-article rows {int(heb(d).sum())}, translated rows {int((~heb(d)).sum())}")
assert not (set(out['train_CJ']._a) & set(out['validation_CJ']._a))
say(""); say(f"removed in total: train {len(tr) - len(trc)} rows ({100 * (len(tr) - len(trc)) / len(tr):.1f}%), validation {len(va) - len(vac)} rows")
open(os.path.join(HERE, "build_report.txt"), "w").write("\n".join(rep) + "\n")
