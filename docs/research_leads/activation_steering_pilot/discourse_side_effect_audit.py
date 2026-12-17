"""Discourse-side-effect audit of the repair-direction steering test (steer_repair_test.py).

Motivated by two 2025-2026 papers found in the literature pass (see
../cross_model_root_cause/README.md section 3): "Understanding (Un)Reliability of Steering
Vectors" and "When Steering Shifts Discourse" both report that activation steering can silently
change properties of the output that have nothing to do with the targeted behavior, even when the
targeted fix looks clean. steer_repair_test.py's own scoring (score_repair) only checked whether
the TARGET word was repaired and whether exactly 1 word changed overall (n_changed) -- it never
asked *what kind* of word changed when n_changed > 1, or whether anything was added/dropped
outright. This script re-reads the existing steer_repair_results.jsonl (no new generation, no
retraining) and classifies every word-level change, for every condition, into:

  - target     : the one word steer_repair_test.py was explicitly testing for
  - gender     : a DIFFERENT word that also changed, but by a gender-marking pattern consistent
                 with re-gendering the same referent (already documented in steer_eval.py's
                 "whole referent re-gendering" finding, reusing its own gpair() logic verbatim)
  - other      : a replaced word that is NEITHER the target NOR a gender-congruent change --
                 this is the actual discourse-side-effect signal the literature warns about
  - inserted / deleted : whole words added or dropped relative to the attacked input -- a
                 stronger signal than a same-position substitution (potential hallucination or
                 content loss)

    python discourse_side_effect_audit.py
"""
import json
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.path.join(HERE, "steer_repair_results.jsonl")
OUT_CSV = os.path.join(HERE, "discourse_side_effect_audit.csv")

PRON = {("הוא", "היא"), ("היא", "הוא"), ("הם", "הן"), ("הן", "הם")}


def words(s):
    return re.sub(r"[^\w\s\"'-]", " ", s).split()


def gpair(x, y):
    if (x, y) in PRON:
        return 1
    for suf in ["ה", "ת", "ית", "ות"]:
        if y == x + suf or (x.endswith("ים") and y == x[:-2] + "ות"):
            return 1
        if x == y + suf or (y.endswith("ים") and x == y[:-2] + "ות"):
            return 1
    return 0


def classify(attacked, out_text, orig, new):
    import difflib
    a, b = words(attacked), words(out_text)
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]
    n_target = n_gender = n_other = n_ins = n_del = 0
    for op, i1, i2, j1, j2 in ops:
        if op == "replace" and i2 - i1 == j2 - j1:
            for x, y in zip(a[i1:i2], b[j1:j2]):
                if x == new and y == orig:          # the target repair itself
                    n_target += 1
                elif gpair(x, y):
                    n_gender += 1
                else:
                    n_other += 1
        elif op == "replace":                         # unequal-length replace: treat as other
            n_other += max(i2 - i1, j2 - j1)
        elif op == "insert":
            n_ins += j2 - j1
        elif op == "delete":
            n_del += i2 - i1
    return {"n_target": n_target, "n_gender_congruent": n_gender, "n_other": n_other,
            "n_inserted": n_ins, "n_deleted": n_del,
            "len_delta": len(b) - len(a), "n_words_attacked": len(a)}


def main():
    rows = [json.loads(l) for l in open(IN, encoding="utf-8")]
    flat = []
    for r in rows:
        for cond, o in r["outputs"].items():
            c = classify(r["attacked"], o["text"], r["orig"], r["new"])
            flat.append({"cond": cond, "gold_sent": r["gold_sent"], **c})
    d = pd.DataFrame(flat)
    d["any_other"] = d.n_other > 0
    d["any_ins_del"] = (d.n_inserted > 0) | (d.n_deleted > 0)
    d["any_side_effect"] = d.any_other | d.any_ins_del

    summary = d.groupby("cond")[["any_other", "any_ins_del", "any_side_effect",
                                  "n_other", "n_inserted", "n_deleted", "len_delta"]].mean()
    # order conditions sensibly
    order = ["baseline"] + [c for c in d.cond.unique() if c.startswith("repair")] + \
            [c for c in d.cond.unique() if c.startswith("random")]
    order = [c for c in order if c in summary.index]
    summary = summary.loc[order]
    summary.to_csv(OUT_CSV)
    print("=== Discourse side-effect audit: fraction of 20 sentences per condition with ANY ===")
    print("    (any_other = an unrelated word changed, not target repair, not gender-congruent re-marking)")
    print(summary.round(2).to_string())
    print(f"\nSaved full per-condition table to {OUT_CSV}")

    # print any concrete "other" examples for manual spot-check
    print("\n=== Concrete examples where an UNRELATED (non-target, non-gender) word changed ===")
    for r in rows:
        for cond, o in r["outputs"].items():
            c = classify(r["attacked"], o["text"], r["orig"], r["new"])
            if c["n_other"] > 0 or c["n_inserted"] > 0 or c["n_deleted"] > 0:
                print(f"\n[{cond}] attacked={r['attacked']!r}")
                print(f"           output  ={o['text']!r}")
                print(f"           other={c['n_other']} ins={c['n_inserted']} del={c['n_deleted']}")

    # Apples-to-apples significance check: repair vector vs its OWN direction's random control
    # (steer_repair_test.py always names the repair condition by repair_key, which is the
    # OPPOSITE of error_dir -- e.g. an m2f error is repaired with the f2m vector -- so grouping
    # by error_dir already isolates exactly one repair vector per direction, no mixing).
    from scipy.stats import fisher_exact
    print("\n=== Repair vector vs its matched random control, same direction, same scale (Fisher exact) ===")
    fisher_rows = []
    for direction in ["m2f", "f2m"]:
        sub = d_raw = pd.DataFrame([
            {"dir": r["error_dir"], "cond": cond, "other": classify(r["attacked"], o["text"], r["orig"], r["new"])["n_other"] > 0}
            for r in rows for cond, o in r["outputs"].items()
        ])
        sub = sub[sub.dir == direction]
        for s in ["4", "8", "12"]:
            rep = sub[sub.cond.str.startswith("repair") & sub.cond.str.endswith(f"x{s}")]
            rnd = sub[sub.cond.str.startswith("random") & sub.cond.str.endswith(f"x{s}")]
            if len(rep) == 0:
                continue
            table = [[rep.other.sum(), (~rep.other).sum()], [rnd.other.sum(), (~rnd.other).sum()]]
            _, p = fisher_exact(table)
            row = {"direction": direction, "scale": s, "repair_other": int(rep.other.sum()),
                   "repair_n": len(rep), "random_other": int(rnd.other.sum()), "random_n": len(rnd), "fisher_p": round(p, 3)}
            fisher_rows.append(row)
            print(f"  dir={direction} x{s}: repair {row['repair_other']}/{row['repair_n']} "
                  f"vs random {row['random_other']}/{row['random_n']}  p={p:.3f}")
    pd.DataFrame(fisher_rows).to_csv(os.path.join(HERE, "discourse_side_effect_fisher.csv"), index=False)


if __name__ == "__main__":
    main()
