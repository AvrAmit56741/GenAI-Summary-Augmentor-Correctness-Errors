"""
exp46_case11_tokenizer_fix.py

Fix for exp45's case-11 Tier-1 tokenizer check: the original wrapper ("ענה במילה אחת בלבד: מה
המילה הבאה? {probe}") added a large, variable amount of its own overhead, swamping the signal.
This version sends each probe as the entire raw user message (temperature=0, max_tokens=1) and
subtracts a measured baseline (an empty-content message) to isolate the chat-template's fixed
per-call overhead from the probe's own token count -- directly comparable to the Qwen3-8B proxy's
tokenizer count for the same string.
"""
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))

try:
    import truststore
    truststore.inject_into_ssl()
except Exception:
    pass
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(REPO, ".env"), override=True)
KEY = os.environ.get("OPENROUTER_API_KEY")
if not KEY:
    sys.exit("OPENROUTER_API_KEY not found")


def call(model, prompt):
    last_err = None
    for attempt in range(5):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0.0, "max_tokens": 1, "reasoning": {"enabled": False}},
                timeout=60,
            )
            resp.raise_for_status()
            return resp.json().get("usage", {})
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"    retry {attempt} after error: {e}", flush=True)
            time.sleep(min(2 ** attempt, 15))
    raise last_err


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")

    model = "qwen/qwen3.8-flash"
    baseline = call(model, "x")["prompt_tokens"]  # single-char baseline, as close to "empty" as the API allows
    baseline_proxy = len(tok("x", add_special_tokens=False).input_ids)
    print(f"baseline (content='x'): real_endpoint={baseline}  proxy={baseline_proxy}\n")

    probes = [" מהעיר", " לעיר", " בעתיד", " להיגרע", "מהעיר לטובת הישות הפלשתינית העתידית"]
    for p in probes:
        real = call(model, p)["prompt_tokens"] - baseline
        proxy = len(tok(p, add_special_tokens=False).input_ids) - baseline_proxy
        match = "MATCH" if real == proxy else "DIFFER"
        print(f"  {p!r:40} real_diff={real:3}  proxy_diff={proxy:3}  {match}")


if __name__ == "__main__":
    main()
