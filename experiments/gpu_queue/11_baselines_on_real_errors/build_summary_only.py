"""Training files for the summary-only encoder: dataset 7's joint files with every article replaced by "-".

    python build_summary_only.py
Writes thesisdatasets/finetune_datasets/7_verifier_released_recipe_clean/train_CJ_summary_only.csv and validation_CJ_summary_only.csv
"""
import os
import pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "thesisdatasets", "finetune_datasets", "7_verifier_released_recipe_clean")
for f in ("train_CJ", "validation_CJ"):
    d = pd.read_csv(os.path.join(D, f + ".csv")); n = len(d); d["premise"] = "-"
    d.to_csv(os.path.join(D, f + "_summary_only.csv"), index=False); print(f + "_summary_only.csv", n, "rows", d.label.value_counts().to_dict())
