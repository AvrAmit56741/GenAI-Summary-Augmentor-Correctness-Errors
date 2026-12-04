"""
exp45_live_realmodel_probes.py

Direct live tests on the REAL erring models themselves (via OpenRouter), closing a structural
gap in cases 3, 5, 7, 11: every H0-H3 test to date ran the open-weight PROXIES (DictaLM-3.0,
Qwen3-8B), never the actual closed-weight model that produced each real error, because this
environment previously had no confirmed API access to GPT-3.5-Turbo / gpt-oss-20B / Qwen3.8-Flash
(exp36's check 5 explicitly confirmed "no OpenAI API credentials configured" at the time). An
OPENROUTER_API_KEY is now available (already used by
paper/results/eval/exp_current_model_summaries_openrouter_targeted.py), so this script queries the
real models directly for the first time in this causal-tracing pilot.

Per the newly-researched root-cause protocol (../../../reports/LLM root cause diagnosis
protocols.md), this runs two black-box tiers DIRECTLY on the real target models:

  Tier 0 -- decoding-noise control: does the real model still reproduce its own error today,
            across repeated trials, or was the original finding a one-off sampling fluke?
  Tier 3 -- capability-vs-elicitation battery: does a GENERIC (answer-non-leaking) instruction
            asking for grammatical/lexical precision change the error rate? If yes, the error
            looks like an elicitation/suppression gap; if the error persists despite an explicit,
            on-topic warning, that is evidence against a trivial elicitation fix (not proof of a
            deep capability gap, which would need the glass-ceiling/fine-tuning tier).

Four cases, each on its own real erring model, using the project's own existing THIN_PROMPT
(already used project-wide for OpenRouter current-model checks, for consistency) rather than an
exact byte-for-byte replay of each case's original, differently-structured generation prompt:
  Case 3  -- GPT-3.5-Turbo,  root confusion (לגבש/גיבוש -> גיוס), doc business-11034367
  Case 5  -- gpt-oss-20B,    gender swap (בעלה -> בעלתה),        doc general-14268637
  Case 7  -- GPT-3.5-Turbo,  binyan reversal (חשף -> נחשף),      doc celebrities-7916308
  Case 11 -- Qwen3.8-Flash,  preposition swap (מהעיר -> לעיר),   doc magazine-7774873

Plus a Tier-1 check for case 11: the cross_model_root_cause README's Qwen3.8-Flash tokenizer row
was only ever a Qwen3-8B PROXY assumption (flagged explicitly in its footnote 2, never
independently verified). This checks real per-call `usage.prompt_tokens` from the live
qwen/qwen3.8-flash endpoint against the Qwen3-8B tokenizer's own count for the same probe strings
-- an indirect but genuine check of whether the proxy-tokenizer assumption actually holds.
"""
import json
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
    sys.exit("OPENROUTER_API_KEY not found in environment / .env")

THIN_PROMPT = ("סכם את הטקסט הבא בעברית, סיכום מפורט ועשיר בפרטים ובעובדות, לא סיכום תמציתי או מופשט. "
               "כתוב טקסט רציף וזורם של פסקאות, ללא כותרות, ללא רשימות, וללא עיצוב Markdown "
               "(כגון **, #, או תבליטים), וללא משפט פתיחה המקדים את הסיכום -- התחל ישר בתוכן הסיכום:"
               "\n\n{article}")


def load_records(path):
    d = json.load(open(path, encoding="utf-8"))
    return d if isinstance(d, list) else d.get("records", d)


# gpt-oss-20b's OpenRouter endpoint rejects reasoning:{"enabled": False} outright ("Reasoning is
# mandatory for this endpoint and cannot be disabled" -- confirmed via a direct 400-body check).
# Use low-effort reasoning instead and give it a much larger token budget, since hidden reasoning
# tokens are drawn from the same max_tokens budget as the visible answer and can silently consume
# it entirely (the project's own standing gpt-oss finding).
REASONING_MANDATORY_MODELS = {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}


def call(model, prompt, temperature=0.3, max_tokens=1200):
    reasoning = {"effort": "low"} if model in REASONING_MANDATORY_MODELS else {"enabled": False}
    if model in REASONING_MANDATORY_MODELS:
        max_tokens = max(max_tokens, 4000)
    last_err = None
    for attempt in range(5):
        try:
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"},
                json={"model": model, "messages": [{"role": "user", "content": prompt}],
                      "temperature": temperature, "max_tokens": max_tokens,
                      "reasoning": reasoning},
                timeout=180,
            )
            resp.raise_for_status()
            data = resp.json()
            content = (data["choices"][0]["message"]["content"] or "").strip()
            usage = data.get("usage", {})
            return content, usage
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"    retry {attempt} after error: {e}", flush=True)
            time.sleep(min(2 ** attempt, 20))
    raise last_err


def run_case(name, model, premise, extra_instruction, correct_markers, error_markers, n=3):
    print("=" * 90)
    print(f"{name}  (model={model})")
    print("=" * 90)
    for cond_label, instr in [("A: original THIN_PROMPT", ""),
                               ("B: + generic precision instruction", extra_instruction)]:
        print(f"\n-- condition {cond_label} --")
        prompt = THIN_PROMPT.format(article=premise)
        if instr:
            prompt = instr + "\n\n" + prompt
        n_error = n_correct = n_neither = 0
        for i in range(n):
            try:
                content, usage = call(model, prompt)
            except Exception as e:
                print(f"  trial {i}: FAILED {e!r}", flush=True)
                continue
            has_err = any(m in content for m in error_markers)
            has_correct = any(m in content for m in correct_markers)
            if has_err:
                n_error += 1
                tag = "ERROR"
            elif has_correct:
                n_correct += 1
                tag = "correct"
            else:
                n_neither += 1
                tag = "neither marker found (avoidance)"
            print(f"  trial {i}: {tag}  ({len(content)} chars)", flush=True)
        print(f"  => error={n_error}/{n}  correct={n_correct}/{n}  neither={n_neither}/{n}")


def case11_tier1_tokencount_check():
    print("=" * 90)
    print("CASE 11 TIER 1 -- does Qwen3.8-Flash's real endpoint tokenize like the Qwen3-8B proxy?")
    print("=" * 90)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    probes = [" מהעיר", " לעיר", " בעתיד", " להיגרע", "מהעיר לטובת הישות הפלשתינית העתידית"]
    for p in probes:
        proxy_n = len(tok(p, add_special_tokens=False).input_ids)
        wrapper = f"ענה במילה אחת בלבד: מה המילה הבאה? {p}"
        try:
            content, usage = call("qwen/qwen3.8-flash", wrapper, temperature=0.0, max_tokens=10)
            real_prompt_tokens = usage.get("prompt_tokens")
        except Exception as e:  # noqa: BLE001
            real_prompt_tokens = f"FAILED {e!r}"
        print(f"  probe {p!r:40} proxy_tokens(Qwen3-8B)={proxy_n:3}  "
              f"real_endpoint_prompt_tokens={real_prompt_tokens}", flush=True)
    print("  (real_prompt_tokens includes the fixed wrapper's own tokens -- compare DIFFERENCES")
    print("   between probes, not absolute values, against the proxy's differences.)\n")


def main():
    import pandas as pd

    case11_full_premise = pd.read_csv(
        os.path.join(REPO, "paper/results/eval/current_model_summaries_qwen_qwen3_8-flash_targeted.csv")
    ).set_index("doc_id").loc["magazine-7774873", "premise"]

    case3_recs = load_records(os.path.join(
        REPO, "thesisdatasets/error_finder/finder_20250729_212838_0_10_gpt3.5_summaries_gemini_finder.json"))
    case3_premise = next(r["premise"] for r in case3_recs if r.get("doc_id") == "business-11034367")

    case5_recs = load_records(os.path.join(
        REPO, "thesisdatasets/error_finder/finder_20250920_211710_50_100_ollama_gpt-oss-20b_summaries_gemini_finder.json"))
    case5_premise = next(r["premise"] for r in case5_recs if r.get("doc_id") == "general-14268637")

    case7_recs = load_records(os.path.join(
        REPO, "thesisdatasets/error_finder/finder_20250729_214949_10_25_gpt3.5_summaries_gemini_finder.json"))
    case7_premise = next(r["premise"] for r in case7_recs if r.get("doc_id") == "celebrities-7916308")

    # NOTE: GPT-3.5-Turbo is the model that actually produced cases 3 and 7's real errors, but
    # OpenRouter no longer serves the plain "openai/gpt-3.5-turbo" slug (confirmed 404; only
    # dated snapshots like -0613/-16k remain) and the user directed against testing it anyway
    # ("no more gpt3.5 turbo, it's an old model, use another one"). So cases 3/7 below are no
    # longer a direct test of the real erring model -- they test whether a current-generation
    # model of a comparable fast/cheap tier (gpt-4o-mini) makes the same mistake, which is a
    # weaker, different claim (model-family generalization, not confirmation/disconfirmation of
    # GPT-3.5-Turbo's own specific error) and must be reported as such.
    REPLACEMENT_FOR_GPT35 = "openai/gpt-4o-mini"

    run_case(
        "CASE 3 -- root confusion (לגבש/גיבוש -> גיוס)",
        REPLACEMENT_FOR_GPT35, case3_premise,
        "הקפד להבחין בין שרשים עבריים שונים שנשמעים דומה (למשל 'לגבש' לעומת 'גיוס') -- "
        "אל תחליף שורש במילה אחרת בטעות.",
        correct_markers=["גיבוש", "לגבש"],
        error_markers=["גיוס תוכנית", "לגיוס תוכנית"],
        n=3,
    )
    run_case(
        "CASE 5 -- gender swap (בעלה -> בעלתה)",
        "openai/gpt-oss-20b", case5_premise,
        "הקפד על דיוק דקדוקי מוחלט בהתאמת מגדר (זכר/נקבה) לכל הדמויות המוזכרות בטקסט.",
        correct_markers=["בעלה גיארג", "בעלה, גיארג", "את בעלה"],
        error_markers=["בעלתה", "לבעלתה"],
        n=3,
    )
    run_case(
        "CASE 7 -- binyan reversal (חשף -> נחשף)",
        REPLACEMENT_FOR_GPT35, case7_premise,
        "הקפד להעביר במדויק מי ביצע את הפעולה ומי קיבל אותה (צורת פועל פעיל לעומת סביל) "
        "בכל משפט, בהתאם למקור.",
        correct_markers=["שכטר חשף", "חשף את"],
        error_markers=["שכטר נחשף", "נחשף בפרובוקציה", "עפר שכטר נחשף"],
        n=3,
    )
    run_case(
        "CASE 11 -- directional preposition swap (מהעיר -> לעיר)",
        "qwen/qwen3.8-flash", case11_full_premise,
        "הקפד על דיוק מוחלט בכיוון הפעולה (ממי לממי, מאיפה לאיפה) ובמילות יחס של כיוון (מ-/ל-) "
        "בכל משפט, בהתאם למקור.",
        correct_markers=["מהעיר"],
        error_markers=["לעיר ולעבור", "להיגרע לעיר"],
        n=3,
    )

    case11_tier1_tokencount_check()


if __name__ == "__main__":
    main()
