"""Post-training audit: does a training stage change a model's preference between the correct and the erroneous
form at the exact place where a real LLM made a Hebrew error?

For each item (article, summary prefix, correct sentence, erroneous sentence) and each checkpoint:
    margin = log P(correct sentence | context) - log P(erroneous sentence | context)
(positive = prefers the correct form). Pairs differ only at the error, so the margin is localized there.

Contexts:
  plain : "מאמר:\n<article>\n\nסיכום:\n<prefix>"   (the same raw text for base and post-trained checkpoints)
  chat  : chat template with a summarization request; the assistant turn starts with <prefix>
          (post-trained checkpoints only; thinking disabled where the template supports it)
Article truncated to MAX_ART tokens. No training anywhere; forward passes only.

    python score_pairs.py <items.json> <out.jsonl> [model ...]
Run with ~/.cache/morphevalheb_env/bin/python.
"""
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_ART = 3000
MODELS = {
    "dicta3-1.7b-base": ("dicta-il/DictaLM-3.0-1.7B-Base", False),
    "dicta3-1.7b-instruct": ("dicta-il/DictaLM-3.0-1.7B-Instruct", True),
    "dicta3-1.7b-thinking": ("dicta-il/DictaLM-3.0-1.7B-Thinking", False),
    "qwen3-1.7b-base": ("Qwen/Qwen3-1.7B-Base", False),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", True),
}
DEV = "mps" if torch.backends.mps.is_available() else "cpu"


def logp(model, ctx_ids, tgt_ids):
    ids = torch.tensor([ctx_ids + tgt_ids], device=DEV)
    pos = torch.arange(len(ctx_ids) - 1, ids.shape[1] - 1, device=DEV)
    with torch.no_grad():
        h = model.model(ids).last_hidden_state[0, pos]          # only the target positions go through the LM head
        lp = torch.log_softmax(model.lm_head(h).float(), -1)
    return lp[torch.arange(len(pos), device=DEV), ids[0, len(ctx_ids):]].sum().item()


def contexts(tok, item, chat):
    art = tok.convert_tokens_to_string(tok.tokenize(item["article"])[:MAX_ART])
    prefix = item["prefix"].rstrip()
    out = {"plain": f"מאמר:\n{art}\n\nסיכום:\n{prefix}"}
    if chat:
        msgs = [{"role": "user", "content": f"סכם את המאמר הבא בעברית:\n\n{art}"}]
        try:
            head = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            head = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        out["chat"] = head + prefix
    return out, (" " if prefix else "")


def main():
    items = json.load(open(sys.argv[1]))
    out_path = sys.argv[2]
    names = sys.argv[3:] or list(MODELS)
    done = set()
    if os.path.exists(out_path):
        done = {(r["model"], r["finding_id"], r["ctx"]) for r in map(json.loads, open(out_path))}
    for name in names:
        repo, chat = MODELS[name]
        tok = AutoTokenizer.from_pretrained(repo)
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float32).to(DEV).eval()
        t0, n = time.time(), 0
        for it in items:
            ctxs, sep = contexts(tok, it, chat)
            for cname, ctx in ctxs.items():
                if (name, it["finding_id"], cname) in done:
                    continue
                c_ids = tok(ctx, add_special_tokens=False).input_ids
                tc = tok(sep + it["correct_sentence"], add_special_tokens=False).input_ids
                te = tok(sep + it["err_sentence"], add_special_tokens=False).input_ids
                lc, le = logp(model, c_ids, tc), logp(model, c_ids, te)
                with open(out_path, "a") as fh:
                    fh.write(json.dumps({"model": name, "finding_id": it["finding_id"], "family": it["family"],
                                         "ctx": cname, "lp_correct": lc, "lp_error": le, "margin": lc - le,
                                         "ntok_correct": len(tc), "ntok_error": len(te),
                                         "margin_per_tok": lc / len(tc) - le / len(te)},
                                        ensure_ascii=False) + "\n")
                n += 1
        print(f"{name}: {n} scores in {time.time() - t0:.0f}s", flush=True)
        del model
        if DEV == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
