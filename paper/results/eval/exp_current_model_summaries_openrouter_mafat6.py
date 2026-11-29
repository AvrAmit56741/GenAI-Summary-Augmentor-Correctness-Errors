"""Generation half of the six-model OpenRouter wave (see exp_current_model_summaries_openrouter_mafat6_pick.py
for the disjoint-article precompute this depends on). Reuses _call_one/qc_checks/THIN_PROMPT verbatim
from exp_current_model_summaries_openrouter_targeted.py so results are directly comparable to the
Qwen3.8-Flash / DeepSeek V4 Pro 0813 rounds already run that way.

    python exp_current_model_summaries_openrouter_mafat6.py <openrouter-model-id> <model_idx 0-5> [n]

[n] (optional, default 25): how many of this model's 25 assigned articles to actually generate --
pass a small number (e.g. 5) for a smoke test before committing to the full slice. A smoke-test run's
output file is suffixed "_smoke<n>" so it never collides with (or gets silently finished by) the full
25-article run's output/resume file.

    python exp_current_model_summaries_openrouter_mafat6.py z-ai/glm-4.7-flash 0
    python exp_current_model_summaries_openrouter_mafat6.py mistralai/ministral-14b-2512 1
    python exp_current_model_summaries_openrouter_mafat6.py qwen/qwen3-32b 2
    python exp_current_model_summaries_openrouter_mafat6.py qwen/qwen3.8-flash 3
    python exp_current_model_summaries_openrouter_mafat6.py deepseek/deepseek-v4-pro-0813 4
    python exp_current_model_summaries_openrouter_mafat6.py moonshotai/kimi-k2.6 5

model_idx must match the slot the pick script assigned that model (see MODEL_SLOTS there) -- it is
what makes the 6 article sets disjoint, since each invocation only ever reads its own fixed 25-row
slice of the static assignment CSV (no live re-computation, so no race condition between parallel runs).
"""
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_current_model_summaries_openrouter_targeted import _call_one, qc_checks, THIN_PROMPT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ASSIGNMENT = os.path.join(HERE, "current_model_summaries_mafat6_assignment.csv")


def main():
    model = sys.argv[1]
    model_idx = int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 25

    import pandas as pd
    assign = pd.read_csv(ASSIGNMENT)
    arts = assign[assign.model_idx == model_idx].reset_index(drop=True).iloc[:n]
    if arts.empty:
        sys.exit(f"no rows for model_idx={model_idx} in {ASSIGNMENT} -- run the _pick script first")

    tag = re.sub(r"[^A-Za-z0-9_-]", "_", model)
    suffix = f"_smoke{n}" if n < 25 else ""
    out = os.path.join(HERE, f"current_model_summaries_{tag}_mafat6{suffix}.csv")

    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(REPO, ".env"), override=True)
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("OPENROUTER_API_KEY not found in environment / .env")

    print(f"model={model} model_idx={model_idx}: {len(arts)} disjoint never-used-anywhere MAFAT "
          f"articles (sources: {arts.source.value_counts().to_dict()})", flush=True)

    jsonl_path = out.replace(".csv", "_raw.jsonl")
    done_doc_ids = set()
    if os.path.exists(jsonl_path):
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    done_doc_ids.add(json.loads(line)["doc_id"])
        print(f"Resuming: {len(done_doc_ids)} rows already done in {jsonl_path}", flush=True)

    with open(jsonl_path, "a", encoding="utf-8") as jf:
        for i, r in enumerate(arts.itertuples()):
            if r.doc_id in done_doc_ids:
                print(f"  [{i + 1}/{len(arts)}] {r.doc_id} (already done, skipping)", flush=True)
                continue
            prompt = THIN_PROMPT.format(article=r.premise)
            t0 = time.time()
            summary = _call_one(key, model, prompt)
            dt = time.time() - t0
            row = {"doc_id": r.doc_id, "source": r.source, "premise": r.premise,
                   "generative_summary": summary, "model": model, "prompt_style": "thin",
                   "gen_seconds": round(dt, 1)}
            jf.write(json.dumps(row, ensure_ascii=False) + "\n")
            jf.flush()
            print(f"  [{i + 1}/{len(arts)}] {r.doc_id} ({dt:.1f}s, {len(summary)} chars)", flush=True)

    import pandas as pd
    rows = [json.loads(l) for l in open(jsonl_path, encoding="utf-8") if l.strip()]
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\nsaved {len(rows)} summaries -> {out}")
    qc_checks(df)


if __name__ == "__main__":
    main()
