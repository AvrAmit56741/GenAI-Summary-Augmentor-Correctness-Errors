"""Fill verifier_p_faithful for the items of the key that have none (the newer_unflagged group).
Released verifier, scored as in paper/results/eval/run_eval.py (whole article and summary, max length 3,072).
Run with the project environment: python score_unflagged.py"""
import os, sys, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "paper", "results", "eval"))
import run_eval as R
key = pd.read_csv(os.path.join(HERE, "key_DO_NOT_SHARE.csv"), encoding="utf-8-sig")
items = pd.read_csv(os.path.join(HERE, "items.csv"), encoding="utf-8-sig").set_index("item_id")
todo = key[key.verifier_p_faithful.isna()]
print("to score:", len(todo), todo.group.value_counts().to_dict())
if len(todo):
    tok, model = R.load_cls("NLI-hebrew-binary-correctness-metric")
    for i, r in todo.iterrows():
        enc = tok(str(items.article[r.item_id]), str(items.summary[r.item_id]), return_tensors="pt", truncation=True, max_length=3072).to(R.device())
        with torch.no_grad():
            key.loc[i, "verifier_p_faithful"] = float(torch.softmax(model(**enc).logits.float(), -1)[0, 1])
    key.to_csv(os.path.join(HERE, "key_DO_NOT_SHARE.csv"), index=False, encoding="utf-8-sig")
print(key.groupby("group").verifier_p_faithful.agg(["count", "median", lambda s: (s < 0.5).mean(), lambda s: (s < 0.9945).mean()]).round(4))
