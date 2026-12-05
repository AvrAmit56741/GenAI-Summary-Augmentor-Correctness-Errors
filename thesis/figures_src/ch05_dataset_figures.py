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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv"
OUT = ROOT / "thesis/overleaf/latex/content/images"

HEBREW = {"construct_state_confusion", "hebrew_root_pattern_confusion", "pronoun_reference_errors",
          "specificity_shift_errors", "verb_tense_swap", "idiom_collocation_corruption",
          "verb_gender_swap", "morphological_connective_confusion", "noun_gender_swap",
          "directional_preposition_swap", "homographic_gender_errors"}
LOGICAL = {"number_swap", "sentence_negation", "measure_unit_swap"}
GROUP_COLOR = {"Hebrew morpho-syntactic": "#4D4D4D", "Logical": "#7F7F7F", "Entity": "#BFBFBF"}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "pdf.fonttype": 42})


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
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.barh([k.replace("_", " ") for k, _ in items], [v for _, v in items],
            color=[GROUP_COLOR[group_of(k)] for k, _ in items])
    for i, (_, v) in enumerate(items):
        ax.text(v + 8, i, str(v), va="center", fontsize=7)
    ax.set_xlabel(f"Unfaithful summaries containing the family (of {len(neg)})")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP_COLOR.values()]
    ax.legend(handles, GROUP_COLOR.keys(), loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "ch05_family_distribution.pdf")

    # ---- figure 2: families per negative ----
    vc = n_fam.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    ax.bar(vc.index, vc.values, color="#7F7F7F")
    ax.axvline(n_fam.median(), color="#C0392B", ls="--", lw=1)
    ax.text(n_fam.median() + 0.2, vc.max() * 0.95, f"median = {int(n_fam.median())}",
            color="#C0392B", fontsize=8)
    ax.set_xlabel("Number of distinct error families in one unfaithful summary")
    ax.set_ylabel("Summaries")
    ax.set_xticks(vc.index)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "ch05_families_per_negative.pdf")

    # ---- figure 3: composition by source ----
    comp = inj.assign(kind=np.where(inj.label == "contradiction", "Unfaithful (injected)",
                       np.where(inj["method"].isna(), "Faithful (reference)", "Faithful (rewrite)")))
    tab = comp.groupby(["source", "kind"]).size().unstack(fill_value=0)
    tab = tab.loc[tab.sum(axis=1).sort_values().index]
    colors = {"Faithful (reference)": "#BFBFBF", "Faithful (rewrite)": "#7F7F7F",
              "Unfaithful (injected)": "#4D4D4D"}
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    left = np.zeros(len(tab))
    for k in colors:
        if k in tab:
            ax.barh(tab.index, tab[k], left=left, color=colors[k], label=k)
            left += tab[k].values
    for i, total in enumerate(left):
        ax.text(total + 8, i, str(int(total)), va="center", fontsize=7)
    ax.set_xlabel("Article--summary pairs")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "ch05_source_composition.pdf")


if __name__ == "__main__":
    main()
