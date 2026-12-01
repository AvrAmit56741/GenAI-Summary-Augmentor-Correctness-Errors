"""
Repair-direction test for the activation-steering pilot. steer.py and steer_eval.py only ever
tested the error-INDUCING direction: start from a CORRECT sentence and add a gender vector to see
if it breaks the model's agreement. This tests the open item recorded in
docs/research_leads/README.md section 2.5 #1 ("apply the activation-steering vector in the repair
direction, on an existing erroneous generation, instead of only the error-inducing direction on a
clean one"):

Method: reuse the exact held-out test split and trained vectors (steer_vectors.npz) from
steer_eval.py -- no retraining, same train/test doc split (seed=0), so there is no leakage and the
comparison is apples-to-apples. For each held-out (gold_sent, attacked) pair, ask the model to
"repeat exactly" the ALREADY-ERRONEOUS (attacked) sentence. Baseline (no steering) should just
parrot the wrong form back verbatim, since that is what a "repeat verbatim" instruction normally
does -- this is the broken starting point we are trying to fix, mirroring how exp27/exp28 tested
DoLa on an already-wrong forced continuation rather than a clean one.

Then add the OPPOSITE-direction vector at several scales: if the error pushed masc(correct) ->
fem(error) (dir="m2f" in steer_eval's naming, which names the error's direction, not the repair's),
repair by applying the "f2m" vector, which points from a fem-correct sentence toward a masc-error
one, i.e. generically "toward masculine marking" -- the opposite of what broke the sentence. And
vice versa for dir="f2m" errors. A norm-matched random vector is included as a control, exactly as
in steer.py/steer_eval.py, to rule out "any big perturbation" as the explanation for any observed
repair.

    python steer_repair_test.py [n]   # n = total held-out sentences tested (default 20, half/half)
"""
import difflib
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import steer_eval as SE  # reuse edits(), split(), load(), LAYER, VEC, PROMPT -- no duplication

OUT = os.path.join(HERE, "steer_repair_results.jsonl")
SCALES = [float(x) for x in os.environ.get("SCALES", "4,8,12").split(",")]


def words(s):
    return re.sub(r"[^\w\s\"'-]", " ", s).split()


def score_repair(out_text, r):
    w = words(out_text)
    repaired = r.new not in w and r.orig in w  # the ORIGINAL correct word is back, error word is gone
    att_w = words(r.attacked)
    ops = [o for o in difflib.SequenceMatcher(None, att_w, w, autojunk=False).get_opcodes() if o[0] != "equal"]
    n_changed = sum(max(i2 - i1, j2 - j1) for _, i1, i2, j1, j2 in ops)
    return {
        "repaired": repaired,
        "clean_repair": repaired and n_changed == 1,       # only the target word changed
        "unchanged_wrong": out_text.strip() == r.attacked.strip(),
        "n_changed": n_changed,
    }


def main(n=20):
    import torch

    _, te = SE.split(SE.edits())  # same seed=0 doc split steer_eval.py uses -- same held-out docs
    te = te[te.n_words <= 25].drop_duplicates("gold_sent")
    te = pd.concat([te[te.dir == k].sample(frac=1, random_state=2) for k in ["m2f", "f2m"]])
    te = te.groupby("dir").head(n // 2)
    print(f"testing {len(te)} held-out erroneous sentences: {te.dir.value_counts().to_dict()}")

    V = dict(np.load(SE.VEC))
    tok, m, dev = SE.load()
    state = {"v": None}

    def hook(mod, inp, out):
        if state["v"] is None:
            return out
        hs = out[0] if isinstance(out, tuple) else out
        hs = hs + state["v"].to(hs.dtype)
        return (hs,) + tuple(out[1:]) if isinstance(out, tuple) else hs

    handle = m.model.layers[SE.LAYER - 1].register_forward_hook(hook)

    results = []
    for r in te.itertuples():
        # error went r.orig -> r.new along r.dir (steer_eval's naming: "m2f" = orig was masc,
        # attacked introduced the fem error). Repair must push the OPPOSITE way.
        repair_key = "f2m" if r.dir == "m2f" else "m2f"
        conds = (
            [("baseline", None, 0.0)]
            + [(f"repair({repair_key}) x{s:g}", repair_key, s) for s in SCALES]
            + [(f"random x{s:g}", "random", s) for s in SCALES]
        )
        msgs = [{"role": "user", "content": SE.PROMPT.format(sentence=r.attacked)}]
        x = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                return_tensors="pt").to(dev)

        row = {"gold_sent": r.gold_sent, "attacked": r.attacked, "orig": r.orig, "new": r.new,
               "error_dir": r.dir, "repair_key": repair_key, "outputs": {}}
        print(f"\n[{r.dir} error -> repair via {repair_key}]  orig(correct)={r.orig!r}  "
              f"new(error, currently in sentence)={r.new!r}")
        for name, k, s in conds:
            state["v"] = None if k is None else torch.tensor((V[k] * s).astype(np.float32), device=dev)
            with torch.no_grad():
                o = m.generate(**x, max_new_tokens=int(len(tok(r.attacked)["input_ids"]) * 1.5) + 10,
                                do_sample=False, pad_token_id=tok.eos_token_id)
            out_text = tok.decode(o[0][x["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            sc = score_repair(out_text, r)
            row["outputs"][name] = {"text": out_text, **sc}
            print(f"  [{name:22s}] repaired={sc['repaired']!s:5}  text={out_text[:90]!r}")
        results.append(row)
        state["v"] = None

    handle.remove()
    with open(OUT, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nSaved {len(results)} rows to {OUT}")

    flat = [{"cond": name, **{k: v for k, v in o.items() if k != "text"}}
            for row in results for name, o in row["outputs"].items()]
    summary = pd.DataFrame(flat).groupby("cond")[["repaired", "clean_repair", "unchanged_wrong"]].mean()
    print("\n=== SUMMARY (fraction of held-out erroneous sentences) ===")
    print(summary.round(2).to_string())
    summary.to_csv(os.path.join(HERE, "steer_repair_summary.csv"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 20)
