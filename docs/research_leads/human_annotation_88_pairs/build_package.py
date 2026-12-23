"""Annotation package for the 88 real error/correction pairs (blind).

    python build_package.py        (needs pandas; reads repository files only)

Each item is one real LLM error with its minimal correction (paper/results/eval/posttrain_audit/items.json, the 6
rejected items dropped). The annotator sees the article, the summary text that precedes the sentence, and the two
versions of the sentence as "sentence 1" and "sentence 2" in random order. Nothing shown says which version the LLM
wrote, which model wrote it, or what kind of error was recorded.
Writes  items.csv                 what annotators see (also read by the web page)
        key_DO_NOT_SHARE.csv      which sentence is the erroneous one, model, family, edit, fold of experiment 9
        sheet_annotator_A.csv, sheet_annotator_B.csv   the same items with empty answer columns, for work in a spreadsheet
Order and sides are random with seed 0, so a rebuild gives the same files.
"""
import json, os, random
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", "..", "..")
import re
# e-mail addresses and phone numbers printed in the articles are not kept
norm = lambda x: re.sub(r"(?<!\d)(?:\+972[- ]?|0)(?:5\d|[2-489]|7\d)[- ]?\d{3}[- ]?\d{4}(?!\d)|(?<!\d)1[- ]?[78]00[- ]?\d{2,3}[- ]?\d{3,4}(?!\d)|\*\d{4}(?!\d)", "[phone]",
                        re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "[email]", " ".join(str(x).split())))
items = [x for x in json.load(open(os.path.join(REPO, "paper", "results", "eval", "posttrain_audit", "items.json"))) if x["verdict"] != "REJECT"]
pairs_f = os.path.join(REPO, "thesisdatasets", "finetune_datasets", "8_real_error_pairs", "real_pairs.csv")
fold = dict(zip(pd.read_csv(pairs_f).finding_id.astype(str), pd.read_csv(pairs_f).fold)) if os.path.exists(pairs_f) else {}
rnd = random.Random(0); order = list(range(len(items))); rnd.shuffle(order); rows, key = [], []
for n, i in enumerate(order, 1):
    x = items[i]; err_first = rnd.random() < 0.5; e, c = norm(x["err_sentence"]), norm(x["correct_sentence"]); iid = f"P{n:02d}"
    rows.append(dict(item_id=iid, article=norm(x["article"]), suggested_passage=norm(x.get("source_claim", "")), summary_before=norm(x.get("prefix", "")),
                     sentence_1=e if err_first else c, sentence_2=c if err_first else e))
    key.append(dict(item_id=iid, finding_id=x["finding_id"], erroneous_sentence=1 if err_first else 2, model=x["model"], family=x["family"], edit=x["edit"],
                    llm_verification=x["verdict"], fold=fold.get(str(x["finding_id"]), "")))
d = pd.DataFrame(rows); k = pd.DataFrame(key); assert len(d) == 88 and (d.sentence_1 != d.sentence_2).all() and d.item_id.is_unique
ANSWERS = ["sentence_1_supported", "sentence_2_supported", "meaning_differs", "difference_type", "confidence", "comment"]
d.to_csv(os.path.join(HERE, "items.csv"), index=False, encoding="utf-8-sig"); k.to_csv(os.path.join(HERE, "key_DO_NOT_SHARE.csv"), index=False, encoding="utf-8-sig")
for a in "AB": d.assign(**{c: "" for c in ANSWERS}).to_csv(os.path.join(HERE, f"sheet_annotator_{a}.csv"), index=False, encoding="utf-8-sig")
print(f"items {len(d)}; erroneous sentence shown first in {int((k.erroneous_sentence == 1).sum())}; models {k.model.value_counts().to_dict()}")
print(f"words: article median {int(d.article.str.split().str.len().median())}, sentence median {int(d.sentence_1.str.split().str.len().median())}, text before median {int(d.summary_before.str.split().str.len().median())}; items with a suggested passage {int((d.suggested_passage != '').sum())}")
