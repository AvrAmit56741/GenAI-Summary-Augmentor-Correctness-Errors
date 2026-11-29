"""FineSurE (Song et al., ACL 2024) faithfulness baseline, via OpenRouter -- candidate baseline
proposed alongside FactCG (see docs discussion). Implements Task 1 (fact checking) ONLY: the
other two FineSurE dimensions (completeness/conciseness) need a keyfact list extracted from the
*reference* summary (their Figure 5 prompt) and aren't needed for a faithfulness-only AUC
comparison against MorphEvalHeb/FactCG/SummaC-ZS.

Prompt is the exact text of Figure 3 in the paper (not paraphrased) -- English instructions,
Hebrew transcript/summary content, same convention as every other cross-lingual baseline here.

Faithfulness(D, S) = |sentences marked "no error"| / |total sentences|   (their Eq. 1)

Backbone: openai/gpt-4o-mini via OpenRouter -- same model already used for this project's
"Zero-shot judge (GPT-4o-mini)" Table 1 baseline, so this is a clean same-model ablation
(FineSurE's structured per-sentence decomposition vs. one holistic score).

    python exp_finesure.py smoke10     # 10-pair smoke test, prints everything, no file written
    python exp_finesure.py run 100     # real run, n=100, writes finesure_n100.csv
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

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
BENCH = os.path.join(REPO, "thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv")

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

FACT_CHECK_PROMPT = """You will receive a transcript followed by a corresponding summary. \
Your task is to assess the factuality of each summary sentence across nine categories:
* no error: the statement aligns explicitly with the content of the transcript and is factually consistent with it.
* out-of-context error: the statement contains information not present in the transcript.
* entity error: the primary arguments (or their attributes) of the predicate are wrong.
* predicate error: the predicate in the summary statement is inconsistent with the transcript.
* circumstantial error: the additional information (like location or time) specifying the circumstance around a predicate is wrong.
* grammatical error: the grammar of the sentence is so wrong that it becomes meaningless.
* coreference error: a pronoun or reference with wrong or non-existing antecedent.
* linking error: error in how multiple statements are linked together in the discourse (for example temporal ordering or causal link).
* other error: the statement contains any factuality error which is not defined here.
Instruction:
First, compare each summary sentence with the transcript.
Second, provide a single sentence explaining which factuality error the sentence has.
Third, answer the classified error category for each sentence in the summary.
Provide your answer in JSON format. The answer should be a list of dictionaries whose keys are "sentence", "reason", and "category":
[{{"sentence": "first sentence", "reason": "your reason", "category": "no error"}}, {{"sentence": "second sentence", "reason": "your reason", "category": "out-of-context error"}}]
Transcript:
{transcript}
Summary with {n} sentences:
{summary_lines}
"""


def split_sentences(text):
    return [s.strip() for s in SENT_SPLIT.split(str(text).strip()) if s.strip()]


def build_prompt(premise, hypothesis):
    sents = split_sentences(hypothesis)
    return FACT_CHECK_PROMPT.format(transcript=premise, n=len(sents),
                                     summary_lines="\n".join(sents)), sents


def _call_one(key, model, prompt, max_tokens=2000):
    import requests
    last_err = None
    for attempt in range(5):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0, "max_tokens": max_tokens, "reasoning": {"enabled": False}},
                timeout=120,
            )
            resp.raise_for_status()
            return (resp.json()["choices"][0]["message"]["content"] or "").strip()
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"  retry {attempt} after error: {e}", flush=True)
            time.sleep(min(2 ** attempt, 20))
    raise last_err


HEBREW_GERSHAYIM = re.compile(r"(?<=[א-ת])\"(?=[א-ת])")
# Anchored on the fixed key names -- robust to ANY number of embedded unescaped quotes inside a
# field's content (e.g. a quoted phrase with internal spaces, "כ\"טובה יותר מ...\""), since it
# matches up to the LAST quote immediately followed by the next key, not the first quote found.
FIELD_RE = re.compile(
    r'"sentence"\s*:\s*"(.*?)"\s*,\s*"reason"\s*:\s*"(.*?)"\s*,\s*"category"\s*:\s*"(.*?)"\s*[,}]',
    re.S)


def parse_json(raw):
    """LLMs sometimes wrap JSON in ```json fences or add leading/trailing prose; strip it.
    Three repair stages, each only tried if the previous one fails:
    1. Hebrew-gershayim quotes inside short abbreviations (צה"ל, יו"ר, ק"מ), flanked by Hebrew
       letters on BOTH sides -- a real JSON delimiter quote never is, so this can't eat one.
    2. Invalid `\\'` escapes (JSON has no such escape; some models emit it for English
       apostrophes anyway, e.g. "Moys\\'s comments").
    3. Field-anchored regex extraction keyed on the three fixed field names (sentence/reason/
       category) instead of json.loads -- robust to embedded unescaped quotes anywhere in a
       field's content (e.g. a whole quoted phrase with internal spaces, not just a 2-3 letter
       abbreviation), since each field is captured up to the LAST quote immediately followed by
       the next key name, not the first quote found.
    """
    t = raw.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    m = re.search(r"\[.*\]", t, re.S)
    if m:
        t = m.group(0)
    for attempt in (t, HEBREW_GERSHAYIM.sub(r'\\"', t), HEBREW_GERSHAYIM.sub(r'\\"', t).replace(r"\'", "'")):
        try:
            return json.loads(attempt)
        except json.JSONDecodeError:
            continue
    items = [{"sentence": s, "reason": r, "category": c} for s, r, c in FIELD_RE.findall(t)]
    if not items:
        raise ValueError("no fields extracted by fallback regex either")
    return items


def score_one(key, model, premise, hypothesis, max_tokens=2000):
    prompt, sents = build_prompt(premise, hypothesis)
    raw = _call_one(key, model, prompt, max_tokens=max_tokens)
    try:
        items = parse_json(raw)
    except Exception as e:
        return {"error": f"parse_fail: {e}", "raw": raw[:500], "n_sentences": len(sents)}
    n_no_error = sum(1 for it in items if str(it.get("category", "")).strip().lower() == "no error")
    n_returned = len(items)
    return {
        "faithfulness": n_no_error / len(sents) if sents else None,
        "n_sentences": len(sents), "n_returned": n_returned,
        "categories": [it.get("category") for it in items],
        "reasons": [it.get("reason") for it in items],
    }


def load_bench():
    d = pd.read_csv(BENCH)
    d["uid"] = range(len(d))
    d["y"] = (d.label == "entailment").astype(int)
    return d


def smoke10():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        for line in open(os.path.join(REPO, ".env")):
            if line.startswith("OPENROUTER_API_KEY"):
                key = line.strip().split("=", 1)[1]
    assert key, "OPENROUTER_API_KEY not found"
    model = "openai/gpt-4o-mini"

    d = load_bench()
    faithful = d[d.y == 1].sample(5, random_state=42)
    unfaithful = d[d.y == 0].sample(5, random_state=42)
    sample = pd.concat([faithful, unfaithful]).reset_index(drop=True)

    rows = []
    for i, r in sample.iterrows():
        print(f"\n=== [{i+1}/10] uid={r.uid} doc_id={r.doc_id} true_label={r.label} ===", flush=True)
        res = score_one(key, model, r.premise, r.hypothesis)
        print(json.dumps(res, ensure_ascii=False, indent=1)[:1500], flush=True)
        rows.append({"uid": r.uid, "doc_id": r.doc_id, "label": r.label, "y": r.y, **res})

    df = pd.DataFrame(rows)
    print("\n\n=== SUMMARY ===")
    print(df[["uid", "doc_id", "y", "faithfulness", "n_sentences", "n_returned"]].to_string())
    if df.faithfulness.notna().sum() >= 2:
        from scipy.stats import pointbiserialr
        valid = df.dropna(subset=["faithfulness"])
        r, p = pointbiserialr(valid.y, valid.faithfulness)
        print(f"\npoint-biserial r(y, faithfulness) = {r:.3f} (p={p:.3f}), n={len(valid)}")
    df.to_csv(os.path.join(HERE, "finesure_smoke10.csv"), index=False)
    print("\nsaved -> finesure_smoke10.csv")


def get_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        for line in open(os.path.join(REPO, ".env")):
            if line.startswith("OPENROUTER_API_KEY"):
                key = line.strip().split("=", 1)[1]
    assert key, "OPENROUTER_API_KEY not found"
    return key


def run(n=100, seed=42):
    """Resumable: appends to finesure_n{n}_raw.jsonl as it goes, skips doc done on rerun."""
    key = get_key()
    model = "openai/gpt-4o-mini"
    raw_path = os.path.join(HERE, f"finesure_n{n}_raw.jsonl")

    d = load_bench()
    half = n // 2
    faithful = d[d.y == 1].sample(half, random_state=seed)
    unfaithful = d[d.y == 0].sample(n - half, random_state=seed)
    sample = pd.concat([faithful, unfaithful]).sample(frac=1, random_state=seed).reset_index(drop=True)

    done = set()
    if os.path.exists(raw_path):
        for line in open(raw_path, encoding="utf-8"):
            done.add(json.loads(line)["uid"])
    print(f"resuming: {len(done)} of {n} already done", flush=True)

    t0 = time.time()
    with open(raw_path, "a", encoding="utf-8") as fh:
        for i, r in sample.iterrows():
            if r.uid in done:
                continue
            res = score_one(key, model, r.premise, r.hypothesis)
            row = {"uid": int(r.uid), "doc_id": r.doc_id, "label": r.label, "y": int(r.y), **res}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if (i + 1) % 10 == 0 or i == 0:
                el = time.time() - t0
                print(f"  [{i+1}/{n}] {el:.0f}s elapsed, {el/(i+1):.1f}s/pair", flush=True)

    rows = [json.loads(line) for line in open(raw_path, encoding="utf-8")]
    df = pd.DataFrame(rows).drop_duplicates("uid", keep="last")
    out_csv = os.path.join(HERE, f"finesure_n{n}.csv")
    df.to_csv(out_csv, index=False)

    valid = df.dropna(subset=["faithfulness"])
    n_err = df["faithfulness"].isna().sum()
    print(f"\n=== RESULTS (n={len(df)}, {n_err} parse failures) ===")
    print(f"mean faithfulness | faithful(y=1): {valid[valid.y==1].faithfulness.mean():.3f}  "
          f"unfaithful(y=0): {valid[valid.y==0].faithfulness.mean():.3f}")
    try:
        from sklearn.metrics import roc_auc_score
        auc = roc_auc_score(valid.y, valid.faithfulness)
        print(f"AUC = {auc:.3f}")
    except Exception as e:
        print("AUC failed:", e)
    from scipy.stats import pointbiserialr
    r, p = pointbiserialr(valid.y, valid.faithfulness)
    print(f"point-biserial r = {r:.3f} (p={p:.3g}), n={len(valid)}")
    print(f"\nsaved -> {out_csv}")


if __name__ == "__main__":
    if sys.argv[1] == "smoke10":
        smoke10()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    else:
        raise SystemExit(f"unknown mode {sys.argv[1]}")
