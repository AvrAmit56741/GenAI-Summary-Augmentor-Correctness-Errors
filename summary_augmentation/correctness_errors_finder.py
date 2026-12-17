# -*- coding: utf-8 -*-
"""
Production error-finder entry point. Two modes:

1. (legacy, kept for reference) a single local JSONL file, Windows-path convention from an
   earlier session -- see `legacy_main()`.
2. (current) sample N summaries ACROSS the project's multiple already-generated
   `current_model_summaries_*_targeted.csv` files (diverse models: Kimi K3, DeepSeek V4 Pro,
   Qwen3.8-Flash, Qwen3-32B, GLM-4.7-Flash, Ministral-3-14B, Claude Haiku 4.5, GPT-5.6-Luna) and
   run them through the production `correctness_error_finder()`, using Gemini via OpenRouter
   (`model="gemini_openrouter"`, OPENROUTER_GEMINI_MODEL -- the current most-capable Gemini tier
   OpenRouter serves) as the judge, to test Gemini as an error-finder the same way Claude/GPT
   already have been.

    python -m summary_augmentation.correctness_errors_finder [n_samples]
"""
import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
import datetime
import glob
import json
import os
import sys
from typing import List, Dict

from summary_augmentation.correctness_errors_llm_helper_functions import correctness_error_finder

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
EVAL_DIR = os.path.join(REPO, "paper", "results", "eval")

# One primary (non-offset/round/newpool) file per model, so the sample is spread across
# distinct models rather than over-representing whichever model has the most rounds on disk.
SOURCE_FILES = [
    "current_model_summaries_moonshotai_kimi-k3_targeted.csv",
    "current_model_summaries_deepseek_deepseek-v4-pro-0813_targeted.csv",
    "current_model_summaries_mistral_ministral-3-14b-instruct_targeted.csv",
    "current_model_summaries_openai_gpt-5_6-luna_targeted.csv",
    "current_model_summaries_qwen_qwen3-32b-v1_0_targeted.csv",
    "current_model_summaries_qwen_qwen3_8-flash_targeted.csv",
    "current_model_summaries_us_anthropic_claude-haiku-4-5-20251001-v1_0_targeted.csv",
    "current_model_summaries_zai_glm-4_7-flash_targeted.csv",
]


def sample_across_models(n_total=50, seed=42):
    """Stratified sample: draw as evenly as possible across SOURCE_FILES' models, then trim/pad
    to exactly n_total so every model contributes roughly n_total/len(SOURCE_FILES) rows."""
    import pandas as pd
    frames = []
    for fname in SOURCE_FILES:
        path = os.path.join(EVAL_DIR, fname)
        if not os.path.exists(path):
            print(f"  (skipping missing file: {fname})")
            continue
        df = pd.read_csv(path).dropna(subset=["premise", "generative_summary"])
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"None of SOURCE_FILES found under {EVAL_DIR}")

    per_model = max(1, -(-n_total // len(frames)))  # ceil division
    picked = [df.sample(n=min(per_model, len(df)), random_state=seed) for df in frames]
    combined = pd.concat(picked, ignore_index=True)
    if len(combined) > n_total:
        combined = combined.sample(n=n_total, random_state=seed).reset_index(drop=True)
    return combined


def main():
    n_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    judge_model = "gemini_openrouter"

    try:
        import truststore; truststore.inject_into_ssl()
    except Exception:
        pass
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(REPO, ".env"), override=True)

    arts = sample_across_models(n_total=n_samples)
    print(f"sampled {len(arts)} summaries across {arts.model.nunique()} models "
          f"({dict(arts.model.value_counts())}), judge={judge_model}", flush=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_json_path = os.path.join(EVAL_DIR, f"finder_{timestamp}_multimodel_gemini_openrouter_finder.json")
    output_csv_path = os.path.join(EVAL_DIR, f"finder_{timestamp}_multimodel_gemini_openrouter_finder.csv")

    records: List[Dict] = []
    for i, r in enumerate(arts.itertuples()):
        print(f"[{i + 1}/{len(arts)}] analyzing doc_id={r.doc_id} (model={r.model})", flush=True)
        premise = str(r.premise).strip()
        hypothesis = str(r.generative_summary).strip()
        result = correctness_error_finder(premise, hypothesis, model=judge_model)
        if not result or not result.summary_article_heb_correctness_errors:
            print("    -> 0 findings")
            continue
        print(f"    -> {len(result.summary_article_heb_correctness_errors)} finding(s)")
        for err in result.summary_article_heb_correctness_errors:
            records.append({
                'premise': premise,
                "generative_summary": hypothesis,
                'correctness_error_name': err.correctness_error_name,
                'correctness_error_reasoning': err.correctness_error_reasoning,
                'mrl_unique_hebrew_features': err.mrl_unique_hebrew_features,
                'evidence_from_summary': err.evidence_from_summary,
                'why_its_factual_error': err.why_its_factual_error,
                'evidence_from_source_article': err.evidence_from_source_article,
                'severity': err.severity,
                'doc_id': r.doc_id,
                'source': getattr(r, "source", None),
                'generating_model': r.model,
                'judge_model': judge_model,
                'label': 'entailment',
            })

    with open(output_json_path, 'w', encoding='utf-8') as out_json:
        json.dump(records, out_json, ensure_ascii=False, indent=2)

    if records:
        import csv
        fieldnames = list(records[0].keys())
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as out_csv:
            writer = csv.DictWriter(out_csv, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    print(f"\nWrote {len(records)} records to:\n  JSON: {output_json_path}\n  CSV:  {output_csv_path}")


def legacy_main():
    """Original single-local-JSONL-file entry point (Windows-path convention), kept for
    reference -- not used by the current multi-model Gemini-via-OpenRouter run."""
    start_row = 85
    end_row = 95
    input_jsonl_path = r"C:\Users\amita\Desktop\Thesis\summaries_ollama_qwen3-14b_20250923_184510_start_row_150_end_row_250.jsonl"
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_json_path = rf"C:\Users\amita\Downloads\finder_{timestamp}_{start_row}_{end_row}_ollama_gemma3-12b_summaries_gpt_finder.json"
    output_csv_path = rf"C:\Users\amita\Downloads\finder_{timestamp}_{start_row}_{end_row}_ollama_gemma3-12b_summaries_gpt_finder.csv"

    records: List[Dict] = []
    with open(input_jsonl_path, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx < start_row or idx >= end_row:
                continue
            obj = json.loads(line)
            print(f"analyze line {idx}")
            premise = obj.get('text_raw', '').strip()
            hypothesis = obj.get('metadata', {}).get('generative_summaries', [])[-1].get('generative_summary', '').strip()
            result = correctness_error_finder(premise, hypothesis)
            if not result or not result.summary_article_heb_correctness_errors:
                continue
            for err in result.summary_article_heb_correctness_errors:
                records.append({
                    'premise': premise,
                    "ai_summary": obj.get('metadata', {}).get('ai_summary', '').strip(),
                    "generative_summary": obj.get('metadata', {}).get('generative_summaries', [])[-1].get('generative_summary', '').strip(),
                    'correctness_error_name': err.correctness_error_name,
                    'correctness_error_reasoning': err.correctness_error_reasoning,
                    'mrl_unique_hebrew_features': err.mrl_unique_hebrew_features,
                    'evidence_from_summary': err.evidence_from_summary,
                    'why_its_factual_error': err.why_its_factual_error,
                    'evidence_from_source_article': err.evidence_from_source_article,
                    'severity': err.severity,
                    'doc_id': obj['metadata'].get('doc_id'),
                    'source': obj['metadata'].get('source'),
                    'label': 'entailment',
                })

    with open(output_json_path, 'w', encoding='utf-8') as out_json:
        json.dump(records, out_json, ensure_ascii=False, indent=2)
    if records:
        import csv
        fieldnames = list(records[0].keys())
        with open(output_csv_path, 'w', newline='', encoding='utf-8') as out_csv:
            writer = csv.DictWriter(out_csv, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)
    print(f"Wrote {len(records)} records to:\n  JSON: {output_json_path}\n  CSV:  {output_csv_path}")


if __name__ == "__main__":
    main()