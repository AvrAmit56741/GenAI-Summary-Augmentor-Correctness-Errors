# GPU queue runs on the server (started 23 Dec 2026, 23:00)

Repository: branch `updatev1`, commit `e9221b1`. One copy per queue (`repo_A`, `repo_B`, `repo_C`) so that the
scoring caches in `paper/results/eval/` of one queue cannot be read or overwritten by another; `repo_smoke` held the
smoke tests. Python: `~/.conda/envs/mfact` (torch 2.6.0, transformers 4.49.0, scipy 1.7.3, scikit-learn 1.0.2).

## Queues (tmux sessions started by `runner/launch.sh`, detached from SSH and the VPN)

| Queue | Job / GPU | Content |
|---|---|---|
| A | 25832317, RTX 6000 Ada (until ~30 Dec) | exp 8 `CJ` seed 42 -> evaluate -> exp 6 `CPWF` seed 42 -> evaluate -> exp 4 `PWF` seed 42 -> evaluate |
| B | 25840253, RTX 6000 Ada (until ~24 Dec 15:00) | exp 9: `INJ`, `RPI` folds 0-4, partial evaluation, `RP` folds 0-4, evaluation |
| C | 25832317 (shares the GPU with A) | exp 1: full evaluation of R0, R1, R2 x3, R3, then real errors at matched false alarms |

Queue C was planned for the RTX 4090 job 25838145; that job was cancelled at 22:45 (not by this setup), so C shares
queue A's GPU (scoring needs about 3 GB).

Logs: `logs/<Q>.steps_log.txt` (start, end, exit code, minutes of every step), `<Q>.tmux.log` (server only, not copied) (full output),
`runner/status.sh` (summary). wandb project `verifier_gpu_queue` for the `CJ` run (Hugging Face Trainer); the pairwise
runs write `work_*/log.jsonl` and copy it to `verifier_*/training_log.jsonl`.

## Data

Built on the server with the repository's builders: datasets 6, 7 and 8 and `real_error_summaries.csv` (333 rows).
The build reports are identical to the committed ones except the order of tied counts in two lines. Inputs: the
released training, validation and test files and the two files of dataset 2 (symlinks to the server originals,
verified on 22 Dec); the benchmark `combined.csv` from git (same content as the verified copy, LF line endings).
The released verifier is `~/classifier/04122025/classifier/binary/neodictabert-finetuned-binary-041225`
(`all_results.json` identical to the repository's), linked as `~/.cache/morphevalheb_models/NLI-hebrew-binary-correctness-metric`.
`validate_data.py`: see `logs/validate_data_log.txt`.

## Changes to the code (server copies only, not committed)

1. `paper/results/eval/run_eval.py`, `device()`: returned only "mps" or "cpu", so every scoring script would have run
   on the CPU on a CUDA machine. Now "cuda" first.
2. `paper/results/eval/analyze.py`: `kendalltau(...).statistic` does not exist in scipy 1.7.3 (exp 1 failed on it at
   23:08); replaced by `kendalltau(...)[0]`, which works in every version.
3. Queues delete duplicate model copies after a run has copied its model (`work_*/model*`) and the optimizer state of
   HF checkpoints (`trim_work`, `trim_ckpt`). Reason: the home quota was hit during the smoke tests (23 Dec 22:36).
   For the same reason the six first-design models lost their `checkpoint-1000` weights and optimizer state; the
   weights in the parent folders are byte-identical (md5 checked), see `~/verifier_retrain_sparse/outputs/CHECKPOINTS_TRIMMED.txt`.

## Smoke tests (23 Dec 22:33-22:57, `logs/smoke_*_log.txt`)

Tiny versions of every step on the GPU it runs on: `CJ` 4 steps + evaluation, `CPWF` and `PWF` 8 pairs, exp 9 `RPI`
fold 0 and `INJ` 8 pairs + the full exp 9 evaluation, exp 1 evaluation on the 10 longest held-out rows, and the
worst-case scoring batch (4 longest benchmark pairs, 4,096 tokens, fp32: 2.3 GB). All passed after the quota fix.
Measured speed: `CJ` about 2.2-3.1 s per optimizer step (1,140 steps, about 1 hour); pairwise runs about 2 s per step.

## Changes after the launch (23-24 Dec)

- 23:08 exp 1 failed on `kendalltau(...).statistic` (scipy 1.7.3): fixed in every copy (item 2 above), queue C restarted.
- 23:46 a new RTX 4090 job (25844414) runs queue D (`runner/queue_D.sh`): `CJ` seeds 13 and 7, their evaluation,
  then `CI` and `CN` seed 42 and their evaluation, all written to `repo_A/.../released_recipe/outputs` so experiments 7
  and 8 share one table.
- 23:55 exp 1 failed on R2 seed 13 in `exp_k_sensitivity.py`: the model accepts no unedited reference, the threshold
  was the quantile of an empty set. Fixed (NaN instead of a crash; `runner/patch_k.py`), queue C continued with
  `runner/queue_C2.sh` (R2, R3, then matched false alarms). R0 and R1 were complete and are not re-run.
- The three code fixes are committed upstream: `e7c23fd` (CUDA, kendalltau) and `bf80135` (k-sensitivity).
