"""Vanilla zero-shot LLM judge baseline, via OpenRouter, backbone openai/gpt-5.4-mini.

Prompt is VANILLA_SYSTEM_PROMPT from
summary_augmentation/pages/metrics/llm_as_a_judge/vanila_zero_shot.py (copied verbatim, so the
baseline matches the one described in the appendix). Score 1-5, normalized (s-1)/4.

    python exp_zeroshot_judge.py smoke10     # 5 faithful + 5 unfaithful, writes zeroshot_smoke10.csv
    python exp_zeroshot_judge.py smoke10 v2  # same 10 pairs, new prompt -> zeroshot_smoke10_v2.csv
"""
import json
import os
import re
import sys
import time

try:
    import truststore; truststore.inject_into_ssl()
except Exception:
    pass

import pandas as pd

import exp_finesure as fs

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "openai/gpt-5.4-mini"

SYSTEM_PROMPT = (
    "You are an expert evaluator for text summarization factual consistency.\n\n"
    "Given a source document and a generated summary, evaluate whether every "
    "claim in the summary is supported by the source document.\n\n"
    "Scoring scale:\n"
    "  1 — Major hallucinations or direct contradictions of the source\n"
    "  2 — Several unsupported claims; partially inconsistent with source\n"
    "  3 — Mostly consistent; minor unsupported details present\n"
    "  4 — Consistent with at most one minor unsupported detail\n"
    "  5 — Fully faithful; every claim is grounded in the source\n\n"
    "The text may be in Hebrew or English — evaluate in the language of the source.\n\n"
    "Respond in exactly this format:\n"
    "Reasoning: <your 2–3 sentence explanation>\n"
    "Score: <single digit 1–5>"
)
# v2: three minimal edits, each aimed at a failure seen in the smoke test.
SYSTEM_PROMPT_V2 = (
    "You are an expert evaluator for text summarization factual consistency.\n\n"
    "Given a source document and a generated summary, evaluate whether every "
    "claim in the summary is supported by the source document.\n"
    # edit 1: omissions/wording were penalized (smoke uid 135, 3358)
    "Judge factual consistency only: missing information, style and fluency are NOT errors.\n"
    # edit 2: point attention at the single-word errors that make up the benchmark
    "Check every name, number, date, negation, and the gender and number of each word, "
    "and who did what to whom: a single changed word can contradict the source.\n\n"
    # edit 3: any contradiction caps the score (unfaithful pairs got 3-4 in the smoke test)
    "Scoring scale:\n"
    "  1 — Major hallucinations or direct contradictions of the source\n"
    "  2 — At least one detail contradicts or is absent from the source\n"
    "  3 — Mostly consistent; one detail is uncertain\n"
    "  4 — Consistent; only harmless rewording\n"
    "  5 — Fully faithful; every claim is grounded in the source\n\n"
    "The text may be in Hebrew or English — evaluate in the language of the source.\n\n"
    "Respond in exactly this format:\n"
    "Reasoning: <your 2–3 sentence explanation>\n"
    "Score: <single digit 1–5>"
)
PROMPTS = {"v1": SYSTEM_PROMPT, "v2": SYSTEM_PROMPT_V2}
USER_TEMPLATE = "Source Document:\n{source}\n\nSummary:\n{summary}"
SCORE_RE = re.compile(r"Score:\s*\**\s*([1-5])")


def call(key, premise, hypothesis, max_tokens=600, variant="v1"):
    import requests
    last = None
    for attempt in range(5):
        try:
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": MODEL,
                      "messages": [{"role": "system", "content": PROMPTS[variant]},
                                   {"role": "user", "content": USER_TEMPLATE.format(
                                       source=premise, summary=hypothesis)}],
                      "temperature": 0, "max_tokens": max_tokens,
                      "reasoning": {"enabled": False}},
                timeout=120)
            r.raise_for_status()
            j = r.json()
            return (j["choices"][0]["message"]["content"] or "").strip(), j.get("usage", {})
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  retry {attempt}: {e}", flush=True)
            time.sleep(min(2 ** attempt, 20))
    raise last


def score_one(key, premise, hypothesis, variant="v1"):
    raw, usage = call(key, premise, hypothesis, variant=variant)
    m = SCORE_RE.search(raw)
    s = int(m.group(1)) if m else None
    return {"raw_score": s, "score": (s - 1) / 4 if s else None, "reply": raw,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost": usage.get("cost")}


def smoke10(variant="v1"):
    key = fs.get_key()
    d = fs.load_bench()
    sample = pd.concat([d[d.y == 1].sample(5, random_state=42),
                        d[d.y == 0].sample(5, random_state=42)]).reset_index(drop=True)
    rows = []
    for i, r in sample.iterrows():
        res = score_one(key, r.premise, r.hypothesis, variant)
        print(f"[{i+1}/10] uid={r.uid} y={r.y} score={res['raw_score']} "
              f"tok={res['prompt_tokens']}/{res['completion_tokens']} cost={res['cost']}", flush=True)
        print("   ", res["reply"].replace("\n", " | ")[:400], flush=True)
        rows.append({"uid": r.uid, "doc_id": r.doc_id, "y": r.y, **res})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "zeroshot_smoke10.csv" if variant == "v1" else f"zeroshot_smoke10_{variant}.csv"), index=False)
    v = df.dropna(subset=["score"])
    print(f"\nparsed {len(v)}/10; mean score faithful={v[v.y==1].score.mean():.3f} "
          f"unfaithful={v[v.y==0].score.mean():.3f}")
    if v.y.nunique() == 2:
        from sklearn.metrics import roc_auc_score
        print(f"AUC (n={len(v)}, not meaningful at this size) = {roc_auc_score(v.y, v.score):.3f}")
    c = df.cost.dropna()
    if len(c):
        print(f"cost: {c.sum():.4f} USD for {len(c)} pairs -> ~{c.mean()*len(d):.2f} USD for all {len(d)}")


def dev_split(d, seed=0):
    """Prompt-tuning dev set, disjoint by source article from what we report on:
    8 MAFAT-Aug articles + 25 mFACT-He articles (grouped by premise text)."""
    import numpy as np
    rng = np.random.RandomState(seed)
    d = d.copy()
    d["grp"] = d.doc_id.astype(str).where(d.source.notna(), "m_" + d.premise.str[:200])
    maf = d[d.source.notna()].grp.unique(); mf = d[d.source.isna()].grp.unique()
    dev = set(rng.choice(maf, 8, replace=False)) | set(rng.choice(mf, 25, replace=False))
    return d[d.grp.isin(dev)], d[~d.grp.isin(dev)]


def ab_dev():
    from concurrent.futures import ThreadPoolExecutor
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    key = fs.get_key()
    dev, _ = dev_split(fs.load_bench())
    print(f"dev n={len(dev)} pos={dev.y.mean():.2f}", flush=True)
    out = []
    for v in ("v1", "v2"):
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(lambda r: score_one(key, r.premise, r.hypothesis, v),
                              dev.itertuples()))
        df = dev[["uid", "y", "source"]].assign(variant=v, **{k: [x[k] for x in res] for k in res[0]})
        out.append(df)
        ok = df.dropna(subset=["score"])
        print(f"{v}: parsed {len(ok)}/{len(df)}  AUC={roc_auc_score(ok.y, ok.score):.3f}  "
              f"BAcc@>=4={balanced_accuracy_score(ok.y, ok.raw_score >= 4):.3f}  "
              f"mean faithful={ok[ok.y==1].score.mean():.2f} unfaithful={ok[ok.y==0].score.mean():.2f}  "
              f"cost={df.cost.sum():.3f}", flush=True)
        print("   score dist y=1:", ok[ok.y==1].raw_score.value_counts().sort_index().to_dict(),
              " y=0:", ok[ok.y==0].raw_score.value_counts().sort_index().to_dict(), flush=True)
    pd.concat(out).to_csv(os.path.join(HERE, "zeroshot_ab_dev.csv"), index=False)




def run_full(variant="v2", workers="8"):
    """Resumable full run on the benchmark minus the prompt-tuning dev articles.
    Appends one JSON line per pair to zeroshot_{variant}_raw.jsonl; reruns skip scored uids."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    key = fs.get_key()
    _, test = dev_split(fs.load_bench())
    out = os.path.join(HERE, f"zeroshot_{variant}_raw.jsonl")
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["uid"] for l in open(out, encoding="utf-8")}
    todo = test[~test.uid.isin(done)]
    print(f"test n={len(test)}, already done={len(done)}, to do={len(todo)}", flush=True)
    lock, t0, n, cost = threading.Lock(), time.time(), 0, 0.0

    def work(r):
        try:
            res = score_one(key, r.premise, r.hypothesis, variant)
        except Exception as e:  # noqa: BLE001
            res = {"raw_score": None, "score": None, "reply": f"ERROR: {e}", "cost": None}
        return {"uid": int(r.uid), "y": int(r.y), "variant": variant, **res}

    with ThreadPoolExecutor(int(workers)) as ex, open(out, "a", encoding="utf-8") as f:
        for fut in as_completed([ex.submit(work, r) for r in todo.itertuples()]):
            row = fut.result()
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
                n += 1; cost += row.get("cost") or 0
                if n % 100 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)}  {time.time()-t0:.0f}s  cost=${cost:.2f}", flush=True)

if __name__ == "__main__":
    fn = {"smoke10": smoke10, "ab_dev": ab_dev, "run": run_full}[sys.argv[1]]; fn(*sys.argv[2:])
