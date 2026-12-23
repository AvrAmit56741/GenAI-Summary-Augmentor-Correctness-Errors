# Dataset 8: real LLM errors with their minimal corrections

Built on 23 Dec 2026 by `build_real_error_pairs.py` from repository files; used by experiment 9 of
`experiments/gpu_queue/`. The CSV files are not in git.

| File | Content |
|---|---|
| `real_pairs.csv` | 88 rows: `premise` (article), `hypothesis` (LLM summary with a verified error), `original_hypothesis` (the same summary with that sentence corrected), `fold`, `clean_original` (22 rows: the summary has no other recorded error), `n_errors_in_summary`, `model`, `family`, `edit`, `finding_id`, `doc_id` |
| `real_folds.csv` | `doc_id`, `fold` (0 to 4) for the 207 article ids of the 333 real erroneous summaries |

Source of the pairs: `paper/results/eval/posttrain_audit/items.json` (94 items, 6 rejected in verification).
Each erroneous sentence is found in exactly one of the 333 stored summaries; the corrected summary is that summary
with the sentence replaced. Folds are by article id, so all texts of an article are in one fold.
