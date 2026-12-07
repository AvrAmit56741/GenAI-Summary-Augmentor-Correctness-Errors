"""Figures and statistics for thesis Chapter 5 (Injected part of the benchmark).

Input : thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv
Output: thesis/overleaf/latex/content/images/ch05_family_distribution.pdf
        thesis/overleaf/latex/content/images/ch05_families_per_negative.pdf
        thesis/overleaf/latex/content/images/ch05_source_composition.pdf
        (statistics printed to stdout)
Run   : ~/.cache/morphevalheb_env/bin/python thesis/figures_src/ch05_dataset_figures.py
"""
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thesis_figstyle import BLUE, DARK, FULL, LIGHT, NEUTRAL, ORANGE, SKY, VERMILLION, save, size

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv"
OUT = ROOT / "thesis/overleaf/latex/content/images"

HEBREW = {"construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors",
          "specificity_shift_errors", "verb_tense_swap", "idiom_collocation_corruption",
          "verb_gender_swap", "morphological_connective_confusion", "noun_gender_swap",
          "directional_preposition_swap", "homographic_gender_errors"}
LOGICAL = {"number_swap", "sentence_negation", "measure_unit_swap"}
GROUP_COLOR = {"Hebrew morpho-syntactic": BLUE, "Logical": ORANGE, "Entity": SKY}
GROUP_HATCH = {"Hebrew morpho-syntactic": "", "Logical": "////", "Entity": "...."}



def group_of(fam: str) -> str:
    if fam in HEBREW:
        return "Hebrew morpho-syntactic"
    if fam in LOGICAL:
        return "Logical"
    return "Entity"


def main() -> None:
    df = pd.read_csv(CSV)
    df["part"] = np.where(df["source"].notna(), "Injected", "Natural")
    inj = df[df.part == "Injected"]
    neg = inj[inj.label == "contradiction"]
    fam_sets = neg.error_types.fillna("").apply(
        lambda s: sorted({x.strip() for x in s.split(",") if x.strip()}))

    # ---- statistics ----
    words = lambda s: s.astype(str).str.split().str.len()
    refs = inj[(inj.label == "entailment") & inj["method"].isna()]
    print("Injected:", len(inj), "pairs;", inj.doc_id.nunique(), "articles")
    print("label counts:", inj.label.value_counts().to_dict())
    print("rewrite methods:", inj["method"].value_counts().to_dict())
    print("median article words:", words(inj.drop_duplicates("premise").premise).median())
    print("median reference words:", words(refs.hypothesis).median(), "n refs", len(refs))
    print("median negative words:", words(neg.hypothesis).median())
    n_fam = fam_sets.apply(len)
    print("families per negative: median", n_fam.median(), "mean", round(n_fam.mean(), 2),
          "range", n_fam.min(), n_fam.max())
    print("per source:", inj.groupby(["source", "label"]).size().unstack().to_dict())

    # ---- figure 1: family distribution ----
    counts = Counter(f for fs in fam_sets for f in fs)
    items = sorted(counts.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=size(FULL, 0.85))
    bars = ax.barh([k.replace("_", " ") for k, _ in items], [v for _, v in items],
                   color=[GROUP_COLOR[group_of(k)] for k, _ in items], edgecolor="white", lw=0.5)
    for b, (k, _) in zip(bars, items):
        b.set_hatch(GROUP_HATCH[group_of(k)])
    for i, (_, v) in enumerate(items):
        ax.text(v + 8, i, str(v), va="center", fontsize=8.5)
    ax.set_xlabel(f"Unfaithful summaries containing the family (of {len(neg)})")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLOR[g], hatch=GROUP_HATCH[g], edgecolor="white") for g in GROUP_COLOR]
    ax.legend(handles, GROUP_COLOR.keys(), loc="lower right")
    save(fig, "ch05_family_distribution.pdf")

    # ---- figure 2: families per negative ----
    vc = n_fam.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=size(FULL, 0.45))
    ax.bar(vc.index, vc.values, color=LIGHT, edgecolor=DARK, lw=0.5)
    ax.axvline(n_fam.median(), color=VERMILLION, ls="--", lw=1)
    ax.set_ylim(0, vc.max() * 1.15)
    ax.text(n_fam.median() + 0.25, vc.max() * 1.07, f"median = {int(n_fam.median())}",
            color=VERMILLION, fontsize=9)
    ax.set_xlabel("Number of distinct error families in one unfaithful summary")
    ax.set_ylabel("Summaries")
    ax.set_xticks(vc.index)
    save(fig, "ch05_families_per_negative.pdf")

    # ---- figure 3: composition by source ----
    comp = inj.assign(kind=np.where(inj.label == "contradiction", "Unfaithful (injected)",
                       np.where(inj["method"].isna(), "Faithful (reference)", "Faithful (rewrite)")))
    tab = comp.groupby(["source", "kind"]).size().unstack(fill_value=0)
    tab = tab.loc[tab.sum(axis=1).sort_values().index]
    colors = {"Faithful (reference)": SKY, "Faithful (rewrite)": BLUE,
              "Unfaithful (injected)": VERMILLION}
    fig, ax = plt.subplots(figsize=size(FULL, 0.42))
    left = np.zeros(len(tab))
    for k in colors:
        if k in tab:
            ax.barh(tab.index, tab[k], left=left, color=colors[k], label=k)
            left += tab[k].values
    for i, total in enumerate(left):
        ax.text(total + 8, i, str(int(total)), va="center", fontsize=8.5)
    ax.set_xlabel("Article--summary pairs")
    ax.legend(loc="lower right")
    save(fig, "ch05_source_composition.pdf")


if __name__ == "__main__":
    main()
