"""
Root-cause Experiment, Step 0: generate FRESH Hebrew summaries with an open-weight
model (DictaLM-3.0-1.7B-Instruct) on real articles, so we have real generation
errors from a model whose internals we can actually patch (unlike the existing
cross-model catalog, which is mostly API-only closed models).

Usage:
    python exp2_generate_summaries.py --n 100
"""
import argparse
import csv
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "dicta-il/DictaLM-3.0-1.7B-Instruct"
DATA_PATH = "/Users/amit.avraham/PycharmProjects/GenAI-Summary-Augmentor-Correctness-Errors/thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv"
OUT_PATH = "/private/tmp/claude-502/-Users-amit-avraham-PycharmProjects-urlf-classification/8d93004e-ad4a-48df-9a33-31c792ea0385/scratchpad/exp2_fresh_summaries.jsonl"
MAX_PREMISE_CHARS = 2500

PROMPT_TMPL = "סכם בקצרה את הכתבה הבאה בעברית, במשפט או שניים, באופן נאמן למקור בלבד:\n\n{article}"


def load_unique_articles(n, seed=0):
    import random
    rows = list(csv.DictReader(open(DATA_PATH, encoding="utf-8")))
    seen = {}
    for r in rows:
        key = r["doc_id"] if r["doc_id"] else r["premise"][:80]
        if key not in seen:
            seen[key] = r
    articles = list(seen.values())
    random.Random(seed).shuffle(articles)
    return articles[:n]


@torch.no_grad()
def generate_one(model, tokenizer, article, device, max_new_tokens=220):
    premise = article["premise"]
    if len(premise) > MAX_PREMISE_CHARS:
        premise = premise[:MAX_PREMISE_CHARS]
    msgs = [{"role": "user", "content": PROMPT_TMPL.format(article=premise)}]
    text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048).to(device)
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = out[0][enc["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main(n):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device: {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print("model loaded", flush=True)

    articles = load_unique_articles(n)
    print(f"generating summaries for {len(articles)} articles", flush=True)

    t0 = time.time()
    with open(OUT_PATH, "w", encoding="utf-8") as fout:
        for i, article in enumerate(articles):
            summary = generate_one(model, tokenizer, article, device)
            rec = {
                "doc_id": article["doc_id"],
                "source": article["source"],
                "premise": article["premise"],
                "generated_summary": summary,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                eta = (len(articles) - i - 1) / rate if rate > 0 else float("inf")
                print(f"  {i+1}/{len(articles)}  ({rate:.2f}/sec, eta {eta/60:.1f} min)", flush=True)

    print(f"done. wrote {OUT_PATH}", flush=True)
    print(f"total time: {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    main(args.n)
