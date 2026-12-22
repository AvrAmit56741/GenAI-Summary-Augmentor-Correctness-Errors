"""Generator x judge blind-spot pilot (round-4 triage, experiment 3).

Question: do LLM judges miss the Hebrew errors that LLM summarizers make, and does a judge do worse on errors made
by its own model (family)?

Data: the verified (erroneous sentence, corrected sentence) pairs of the post-training audit
(posttrain_audit/items.json, REJECT dropped): real errors from 5 generators, each with its article.

Tasks, per judge:
  detect : article + ONE sentence -> "supported? YES/NO". Run on the erroneous and on the corrected sentence.
           miss = YES on the erroneous sentence; false alarm = NO on the corrected one;
           paired = NO on erroneous AND YES on corrected.
  choice : article + both sentences (both orders) -> "which one is supported? 1/2".

Judges: three commercial judges plus, where OpenRouter serves them, the generator models themselves
(self-judging cells). Local verifiers (MorphEvalHeb, HEntailment, HebNLI) are scored on the same pairs.

Selection caveat: every item was originally FOUND by an LLM judge (Gemini / Claude), so miss rates here are a
LOWER bound on the real miss rate.

    python exp_judge_blindspot.py llm [model ...]   -> cache/judge_blindspot.jsonl (resumable)
    python exp_judge_blindspot.py local
    python exp_judge_blindspot.py analyze           -> judge_blindspot_summary.csv, judge_blindspot_matrix.csv
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CACHE = os.path.join(HERE, "cache", "judge_blindspot.jsonl")
JUDGES = ["openai/gpt-5.4-mini", "anthropic/claude-haiku-4.5", "google/gemini-2.5-flash",
          "openai/gpt-3.5-turbo", "openai/gpt-oss-20b", "google/gemma-3-12b-it", "qwen/qwen3-14b"]
SELF = {"openai/gpt-3.5-turbo": "GPT-3.5-Turbo", "openai/gpt-oss-20b": "gpt-oss-20B",
        "google/gemma-3-12b-it": "Gemma-3-12B", "qwen/qwen3-14b": "Qwen3-14B"}
FAMILY = {"openai/gpt-5.4-mini": ["GPT-3.5-Turbo", "gpt-oss-20B"], "google/gemini-2.5-flash": ["Gemma-3-12B"],
          "openai/gpt-3.5-turbo": ["GPT-3.5-Turbo", "gpt-oss-20B"], "openai/gpt-oss-20b": ["GPT-3.5-Turbo", "gpt-oss-20B"],
          "google/gemma-3-12b-it": ["Gemma-3-12B"], "qwen/qwen3-14b": ["Qwen3-14B"]}

P_DETECT = ("You check factual consistency of Hebrew text.\n\nArticle:\n{art}\n\nSentence from a summary of the article:\n{s}\n\n"
            "Is every fact in the sentence supported by the article? Answer with exactly one word: YES or NO.")
P_CHOICE = ("You check factual consistency of Hebrew text.\n\nArticle:\n{art}\n\nTwo versions of a sentence from a summary of the article:\n"
            "1. {a}\n2. {b}\n\nExactly one version is fully supported by the article. Which one? Answer with exactly one character: 1 or 2.")


def items():
    d = pd.DataFrame(json.load(open(os.path.join(HERE, "posttrain_audit", "items.json"))))
    d = d[d.verdict != "REJECT"].reset_index(drop=True)
    return d[["finding_id", "model", "family", "article", "err_sentence", "correct_sentence", "uncertain"]]


def jobs(d):
    out = []
    for r in d.itertuples():
        out.append((r.finding_id, "detect_err", P_DETECT.format(art=r.article, s=r.err_sentence)))
        out.append((r.finding_id, "detect_cor", P_DETECT.format(art=r.article, s=r.correct_sentence)))
        out.append((r.finding_id, "choice_c1", P_CHOICE.format(art=r.article, a=r.correct_sentence, b=r.err_sentence)))
        out.append((r.finding_id, "choice_c2", P_CHOICE.format(art=r.article, a=r.err_sentence, b=r.correct_sentence)))
    return out


def cached():
    c = {}
    if os.path.exists(CACHE):
        for j in map(json.loads, open(CACHE)):
            c[(j["judge"], j["fid"], j["task"])] = j["raw"]
    return c


def put(judge, fid, task, raw):
    with open(CACHE, "a") as fh:
        fh.write(json.dumps({"judge": judge, "fid": fid, "task": task, "raw": raw}, ensure_ascii=False) + "\n")


def llm(models=None, workers=6):
    from concurrent.futures import ThreadPoolExecutor
    import requests
    import exp_finesure as fs
    key = fs.get_key()
    J = jobs(items())

    def call(model, prompt, tries=4):
        err = None
        for a in range(tries):
            try:
                r = requests.post("https://openrouter.ai/api/v1/chat/completions",
                                  headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                                  json={"model": model, "messages": [{"role": "user", "content": prompt}],
                                        "temperature": 0, "max_tokens": 3000}, timeout=120)
                r.raise_for_status()
                return (r.json()["choices"][0]["message"].get("content") or "").strip()
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(2 ** a)
        raise err
    for model in (models or JUDGES):
        c = cached()
        ok = lambda j: (model, j[0], j[1]) in c and not np.isnan((yn if j[1].startswith("detect") else pick)(c[(model, j[0], j[1])]))
        todo = [j for j in J if not ok(j)]
        if not todo:
            continue
        try:
            first = call(model, todo[0][2], tries=2)
        except Exception as e:  # noqa: BLE001
            print("SKIP", model, repr(e)[:160], flush=True)
            continue
        print(model, "first reply:", repr(first[:60]), "| todo", len(todo), flush=True)
        t0 = time.time()

        def one(j):
            try:
                return j, call(model, j[2])
            except Exception as e:  # noqa: BLE001
                return j, None
        with ThreadPoolExecutor(workers) as ex:
            for k, (j, raw) in enumerate(ex.map(one, todo)):
                if raw:
                    put(model, j[0], j[1], raw[:200])
                if k % 100 == 0:
                    print(f"  {model} {k}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)


def local(bs=4):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import run_eval as R
    d = items()
    c = cached()
    specs = [("MorphEvalHeb", os.path.join(R.MODELS, "NLI-hebrew-binary-correctness-metric"), 1),
             ("HEntailment", "ronke21/HEntailment-neodictabert", 0), ("HebNLI", "ronke21/hebnli-neodictabert", 0)]
    for name, path, idx in specs:
        if all((name, f, "detect_err") in c and (name, f, "detect_cor") in c for f in d.finding_id):
            continue
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForSequenceClassification.from_pretrained(path, trust_remote_code=True,
                                                                   torch_dtype=torch.float32).to(R.device()).eval()
        for r in d.itertuples():
            enc = tok([r.article] * 2, [r.err_sentence, r.correct_sentence], return_tensors="pt", padding=True,
                      truncation="only_first", max_length=3072).to(R.device())
            with torch.no_grad():
                p = torch.softmax(model(**enc).logits.float(), -1)[:, idx].cpu().numpy()
            put(name, r.finding_id, "detect_err", float(p[0]))
            put(name, r.finding_id, "detect_cor", float(p[1]))
        print(name, "done", flush=True)
        del model


def yn(raw):
    if isinstance(raw, float):
        return raw
    t = str(raw).upper().replace("*", " ").split()
    t = [w.strip(".,:;\"'") for w in t]
    last = [w for w in t if w in ("YES", "NO")]
    return (1.0 if last[0] == "YES" else 0.0) if last else np.nan


def pick(raw):
    ds = [ch for ch in str(raw) if ch in "12"]
    return int(ds[0]) if ds else np.nan


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def analyze():
    d = items()
    c = pd.DataFrame([json.loads(x) for x in open(CACHE)]).drop_duplicates(["judge", "fid", "task"], keep="last")
    w = c.pivot(index=["judge", "fid"], columns="task", values="raw").reset_index()
    w = w.merge(d[["finding_id", "model", "family"]], left_on="fid", right_on="finding_id")
    rows, mat = [], []
    per_item = {}
    for judge, g in w.groupby("judge"):
        g = g.copy()
        islocal = judge in ("MorphEvalHeb", "HEntailment", "HebNLI")
        if islocal:
            e, k = g.detect_err.astype(float), g.detect_cor.astype(float)
            g["miss"] = (e >= .5).astype(float)
            g["fa"] = (k < .5).astype(float)
            g["choice"] = np.where(k > e, 1.0, np.where(k == e, .5, 0.0))
        else:
            e, k = g.detect_err.map(yn), g.detect_cor.map(yn)
            g["miss"], g["fa"] = e, 1 - k
            c1 = g.get("choice_c1", pd.Series(np.nan, index=g.index)).map(pick)
            c2 = g.get("choice_c2", pd.Series(np.nan, index=g.index)).map(pick)
            g["choice"] = ((c1 == 1).astype(float) + (c2 == 2).astype(float)) / 2
            g.loc[c1.isna() | c2.isna(), "choice"] = np.nan
            g["pos_bias"] = ((c1 == 1).astype(float) + (c2 == 1).astype(float)) / 2
        g["paired"] = ((g.miss == 0) & (g.fa == 0)).astype(float)
        g.loc[g.miss.isna() | g.fa.isna(), "paired"] = np.nan
        v = g.dropna(subset=["miss", "fa"])
        n = len(v)
        lo, hi = wilson(v.miss.sum(), n)
        rows.append({"judge": judge, "n": n, "miss_rate": v.miss.mean(), "miss_lo": lo, "miss_hi": hi,
                     "false_alarm_on_corrected": v.fa.mean(), "paired_correct": v.paired.mean(),
                     "forced_choice_acc": g.choice.mean(), "n_choice": int(g.choice.notna().sum()),
                     "picks_option_1": g.pos_bias.mean() if "pos_bias" in g else np.nan})
        per_item[judge] = v.set_index("fid").miss
        for gen, q in v.groupby("model"):
            mat.append({"judge": judge, "generator": gen, "n": len(q), "miss_rate": q.miss.mean(),
                        "paired_correct": q.paired.mean(),
                        "relation": "self" if SELF.get(judge) == gen else "same family" if gen in FAMILY.get(judge, []) else "other"})
    t = pd.DataFrame(rows).sort_values("miss_rate")
    m = pd.DataFrame(mat)
    t.to_csv(os.path.join(HERE, "judge_blindspot_summary.csv"), index=False)
    m.to_csv(os.path.join(HERE, "judge_blindspot_matrix.csv"), index=False)
    pd.set_option("display.width", 250)
    print(t.round(3).to_string(index=False))
    print("\nMiss rate, judge x generator (n per generator: %s)" % d.model.value_counts().to_dict())
    print(m.pivot(index="judge", columns="generator", values="miss_rate").round(2).to_string())
    rel = m[m.relation != "other"]
    if len(rel):
        print("\nSelf / same-family cells vs the same judge on other generators:")
        for r in rel.itertuples():
            o = m[(m.judge == r.judge) & (m.relation == "other")]
            print(f"  {r.judge:28s} on {r.generator:14s} ({r.relation}, n={r.n}): miss {r.miss_rate:.2f} | others {np.average(o.miss_rate, weights=o.n):.2f} (n={o.n.sum()})")
    # shared blind spots: do judges miss the same items?
    llms = [j for j in per_item if j not in ("MorphEvalHeb", "HEntailment", "HebNLI")]
    if len(llms) >= 2:
        M = pd.DataFrame({j: per_item[j] for j in llms}).dropna()
        k = M.sum(1)
        print(f"\nShared misses over {len(M)} items, {len(llms)} LLM judges: missed by none {int((k == 0).sum())}, "
              f"by all {int((k == len(llms)).sum())}, by at least half {int((k >= len(llms) / 2).sum())}")
        exp_all = float(np.prod(M.mean()))
        print(f"  expected 'missed by all' if judges were independent: {exp_all * len(M):.1f} items; mean pairwise phi "
              f"{M.corr().where(~np.eye(len(llms), dtype=bool)).stack().mean():.2f}")
        fam = d.set_index("finding_id").family.reindex(M.index)
        print("\nMean share of LLM judges that miss, by family (n >= 4):")
        z = pd.DataFrame({"family": fam, "share": M.mean(1)}).groupby("family").share.agg(["size", "mean"])
        print(z[z["size"] >= 4].round(2).sort_index().to_string())
        # link to the audit: items where the 1.7B base LM prefers the erroneous form
        s = pd.read_json(os.path.join(HERE, "posttrain_audit", "scores.jsonl"), lines=True)
        s = s[(s.ctx == "plain") & (s.model == "dicta3-1.7b-base")].drop_duplicates("finding_id", keep="last")
        s["finding_id"] = s.finding_id.astype(str)
        a = pd.DataFrame({"share": M.mean(1)}).join(s.set_index("finding_id").margin, how="inner")
        if len(a) > 10:
            print(f"\nItems where DictaLM-3 1.7B base prefers the ERROR (n={(a.margin < 0).sum()}): judges miss {a[a.margin < 0].share.mean():.2f}; "
                  f"prefers the correction (n={(a.margin > 0).sum()}): judges miss {a[a.margin > 0].share.mean():.2f}; "
                  f"Spearman(margin, miss share) = {a.corr(method='spearman').iloc[0, 1]:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "llm":
        llm(sys.argv[2:] or None)
    else:
        {"local": local, "analyze": analyze}[cmd]()
