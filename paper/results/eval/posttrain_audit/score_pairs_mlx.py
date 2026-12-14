"""MLX version of score_pairs.py for quantized checkpoints (same items, same contexts, same tokenizer).
A bf16 MLX conversion is scored too, as a parity check against the PyTorch fp32 run, so a quantization effect
is not confused with a framework difference.

    python score_pairs_mlx.py <items.json> <out.jsonl> <name>=<mlx_path>[,chat] ...
Run with an environment that has mlx-lm (kept outside the project env).
"""
import json
import os
import sys
import time

import mlx.core as mx
from mlx_lm import load

MAX_ART = 3000


def contexts(tok, item, chat):          # identical to score_pairs.contexts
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


def logp(model, ctx_ids, tgt_ids):
    ids = mx.array([ctx_ids + tgt_ids])
    logits = model(ids)[0, len(ctx_ids) - 1: len(ctx_ids) - 1 + len(tgt_ids)].astype(mx.float32)
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return mx.take_along_axis(lp, mx.array(tgt_ids)[:, None], axis=-1).sum().item()


def main():
    items = json.load(open(sys.argv[1]))
    out_path = sys.argv[2]
    done = set()
    if os.path.exists(out_path):
        done = {(r["model"], r["finding_id"], r["ctx"]) for r in map(json.loads, open(out_path))}
    for spec in sys.argv[3:]:
        name, rest = spec.split("=", 1)
        path, *flags = rest.split(",")
        model, wrapper = load(path)
        tok = getattr(wrapper, "_tokenizer", wrapper)
        t0, n = time.time(), 0
        for it in items:
            ctxs, sep = contexts(tok, it, "chat" in flags)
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
        mx.clear_cache()


if __name__ == "__main__":
    main()
