"""Generation pass on a small HeSum pilot pool (hesum_pilot_assignment.csv) -- a genuinely new,
disjoint article source (3 independent Hebrew journalism sites, human-written reference summaries,
MIT-licensed; see docs/experiments.md for why this was pulled) instead of another MAFAT slice.
Reuses _call_one/THIN_PROMPT verbatim from exp_current_model_summaries_openrouter_targeted.py, same
pattern as exp_current_model_summaries_openrouter_mafat6.py.

    python exp_current_model_summaries_openrouter_hesum.py <openrouter-model-id> [n]
"""
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_current_model_summaries_openrouter_targeted import _call_one, qc_checks, THIN_PROMPT  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ASSIGNMENT = os.path.join(HERE, "hesum_pilot_assignment.csv")


def main():
    model = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 8

    import pandas as pd
    arts = pd.read_csv(ASSIGNMENT).iloc[:n]

    tag = re.sub(r"[^A-Za-z0-9_-]", "_", model)
    out = os.path.join(HERE, f"current_model_summaries_{tag}_hesum_pilot.csv")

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

    print(f"model={model}: {len(arts)} HeSum pilot articles", flush=True)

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
