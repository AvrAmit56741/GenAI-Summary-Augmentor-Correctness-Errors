# Post-training audit: code, data and raw results

Full documentation (question, method, models, data, results, limitations, papers):
[`docs/research_leads/posttrain_audit/README.md`](../../../../docs/research_leads/posttrain_audit/README.md).

Pipeline: `build_items.py` → `make_pilot.py` / `batches/` → `merge_edits.py` → `score_pairs.py` (HF, MPS) and
`score_pairs_mlx.py` (MLX bf16/8-bit/4-bit) → `analyze_audit.py` (output saved in `audit_results.txt`).
Raw scores: `scores.jsonl` (full run, 94 items) and `pilot_scores.jsonl` (23-item pilot).
Corrections awaiting native check: `corrections_for_review.csv`.
