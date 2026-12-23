# Run notes (sparse-error verifier retraining)
- Data: built on the server on 2026-12-22 with build_sparse_error_dataset.py (seed 13); inputs are links to the verified
  server originals. Train-file counts match build_report_expected.txt exactly; validation_sparse.csv has the same totals,
  but 4 families differ by one row in its 300 single-error rows (different pandas version).
- Environment: conda env mfact (transformers 4.49.0, torch 2.6.0), the version that saved the released model.
- runner/run_queue.sh = run_finetune.sh + answers y to the neodictabert trust_remote_code prompt + skips finished runs.
- Batch: the RTX 4090 (24 GB) runs out of memory at batch 2 x accumulation 8, so runs on job 25801849 use
  batch 1 x accumulation 16 (same effective batch 16). Each run records its real settings in training_info_args.json.
- 2026-12-23 00:58: R1 and R3 failed at data loading: validation_sparse.csv has a summary_doc_id column that train_R1.csv and
  train_R3.csv lack (builder bug; datasets refuses extra columns in later files). Fix: added a summary_doc_id column filled with "not_applicable" (an empty one is read as numbers and fails) to
  both train files (originals kept as *_orig_no_summary_doc_id.csv; every original column verified identical). Training reads
  only premise/hypothesis/label, so this changes nothing in the model.
- 2026-12-23 00:06: R2 seed 13 preempted on ee-l40s-01 at step ~578; resumed from checkpoint-500 on the RTX 6000 Ada (job 25802236)
  with the same batch 2 x 8. New queues use runner/run_queue2.sh, which resumes from the newest checkpoint automatically.
