# Screened set of real LLM errors: 416 of the 525 recorded (24 Dec 2026)

From 24 Dec 2026 the project's count of real errors is **416 screened errors**, not the 525 recorded ones.
Wording to use: "LLM judges recorded 525 errors; 416 remain after screening". The 416 are candidates that could not be ruled out.
They are not yet human-confirmed, and they are not yet restricted to the declared families; both are the annotators' decisions.

## How the 416 were obtained

| Step | Errors |
|---|---|
| Recorded by the LLM judges (15 LLMs), `paper/results/eval/all_models_all_findings_master.json` | 525 |
| Removed: the quoted erroneous text is not found in any stored summary (cannot be scored) | 93 |
| Removed: three LLM judges all answer "no factual error", and a reading of each case agreed | 13 |
| Removed: the quoted text contains a foreign-script word (garbled output) | 3 |
| **Kept** | **416** |

The 416: 353 from the five older LLMs, 63 from the ten newer ones; all 15 LLMs; 281 summaries, 189 articles, 395 distinct summary sentences.
Per LLM: DictaLM 2.0 124, Qwen3-14B 74, gpt-oss-20B 65, Gemma-3-12B 55, GPT-3.5-Turbo 35, GLM-4.7-Flash 16, Ministral-3-14B 15, Qwen3-32B 10,
GPT-5.6-Luna 6, Qwen3.8-Flash 5, Claude Haiku 4.5 4, DeepSeek V4 Pro 3, Kimi K2.6 2, DictaLM 3.0 1.7B 1, Kimi K3 1.

## What is known about the 416, and what is not

- 118 were kept without asking the judges because the new sentence verifier flags them (the author's decision). This favours the metric:
  a detection rate on the 416 is an upper bound until those 118 are judged too.
- 118 were judged by two judges only: the Gemini calls failed (the OpenRouter budget ran out). None of them could be removed.
- 60 were confirmed as errors by all three judges. With the 118 flagged by the metric they are the first 178 to annotate.
- Family labels (`family_llm`, GPT-5.4-mini) put 492 of the 525 in a declared family; two stricter LLM checks kept 15 to 25% and agreed with
  each other on 45% of the grades. Family membership is therefore not settled by an LLM.
- The judges were tested on 90 Hebrew sentences with known answers: 76 to 89% of errors caught, 38 to 76% of correct sentences accepted,
  57 to 75% right family. The "all three say no error" rule was right in 15 of 16 removals there, and in 13 of 18 on the real errors.
- Some real errors are wrong only across sentences (an attribution to the wrong person or item); a sentence-level metric cannot see them.

## Files

| File | Content |
|---|---|
| `filtered.csv` | One row per recorded error (525). `keep_for_annotation` marks the 416; `removed` gives the reason; votes, scores, notes. |
| `subsets.csv` | Earlier step: located, family label, strict grade, metric flags; subset 1 (381) and subset 2 (113). |
| `build_subsets.py`, `label_missing_families.py`, `strict_family_check.py` | Location, family labels, strict family grade. |
| `judge_test_known_answers.py`, `judge_test_known_answers_results.csv` | Test of four judge models on sentences with known answers. |
| `filter_sure_non_errors.py`, `judge_votes.jsonl` | The removal-only filter and the judges' answers. |
| `not_located_recheck.csv`, `apply_manual_recheck.py` | Check of the removed errors; 29 removals undone. |

Cost note: the judging used about 19.5 dollars of OpenRouter credit, most of it on Gemini calls that returned no answer and were retried.
Scripts that call an LLM should cap retries and check the real spend.
