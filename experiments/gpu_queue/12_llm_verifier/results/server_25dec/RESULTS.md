# Experiment 12 on the GPU server, 25 Dec: a Hebrew LLM fine-tuned as the verifier

All 7 models of the experiment (LZS, LINJ, LRPI folds 0-4, seed 42) and the out-of-fold evaluation finished.
Code: commit `90066bd` (`CODE_COMMIT.txt`) plus one server-only patch for memory (below). Model weights stay on the
server (`models/*/FILES_ON_SERVER.txt` lists them); everything else is here.

## What was trained

| | |
|---|---|
| Base model | `dicta-il/DictaLM-3.0-1.7B-Instruct` (decoder LLM, 1.7B parameters), bfloat16 |
| Adapters | LoRA (peft): rank 16, all attention and feed-forward projections (`models/*/adapter_config.json`); the base weights are frozen |
| Input | one chat turn: the article, the summary and the question "is everything in the summary supported by the article? answer yes or no" in Hebrew (the template is `prompt` in `models/*/llm_verifier.json` and in `code/experiments/gpu_queue/common/llm_verifier.py`) |
| Score | P(yes) / (P(yes) + P(no)) of the first answer token (token ids in `llm_verifier.json`) |
| Article limit | 6,144 tokens (`maxlen`) |
| Training script | `experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py` with `PW_BACKEND=llm` (the pairwise script of experiment 4): cross-entropy on both sides of a pair, margin between a summary and its erroneous copy, wrong-article rows, Natural rows, dense negatives, faithful replay |
| Hyperparameters | learning rate 1e-4, 2 epochs, 600 injected pairs, `PW_HELD=25` selection pairs per error count (k1-k4), `PW_FAITHFUL=1`, seed 42; LRPI adds the real pairs of the four training folds 4 times (`run.sh`) |
| Gate | LINJ only: training pairs must improve by step 300. Result: `GATE PASSED` (`training_logs/train_LINJ_foldall_seed42_log.txt`) |
| Hardware | one RTX 4090 (24 GB) per queue, two queues in parallel (`logs/queue_L1*`, `logs/queue_L2*`) |
| Environment | `ENVIRONMENT.txt`: python 3.10.16, torch 2.6.0+cu124, transformers 4.56.2, peft 0.21.3 |

| Arm | Training data | Models | Steps | Minutes |
|---|---|---|---|---|
| LZS | none: the LLM as it is | 1 folder naming the base | 0 | 0 |
| LINJ | 600 injected pairs (dataset 6, `train_B2.csv`) | 1, used for all folds | 1,200 | 58 |
| LRPI | 600 injected pairs + the real pairs of 4 folds x 4 (dataset 8, `real_pairs.csv`, 68-73 pairs per fold) | 5, one per held-out fold | 1,744-1,784 | 84-86 each |

Selection numbers at the end of training (`training_logs/*.jsonl`): held-out injected pairs AUC 0.632 at step 0,
0.89-0.92 at the end; faithful summaries flagged 4-8%; Natural accuracy 0.90-0.92.

### Server-only patch: gradient checkpointing (`patch/llm_verifier_py_gradient_checkpointing.diff`)

The first attempt stopped with "CUDA error: illegal instruction" on a 24 GB card; with `CUDA_LAUNCH_BLOCKING=1` it was
an out-of-memory error at 6,144 tokens (`logs/first_attempt_before_gradient_checkpointing/`, `L_debug.txt`). One node
(`L_smoke_09.txt`) gave "CUDA error: an illegal memory access" with code that ran on another node, so that node was
excluded from the later jobs. The fix is two lines in `common/llm_verifier.py`, active only with `LLM_GRAD_CKPT=1`: gradient checkpointing
on the base model (same computation, activations recomputed in the backward pass). Smoke tests with it:
`L_smoke_gc.txt`, `L_smoke_gc2.txt`. Sampled GPU memory during training stayed under 7 GB
(`logs/queue_L*.gpu_util_pct_mem_MiB.txt`).

The evaluation first failed in queue L2 because `paper/results/eval/real_error_summaries.csv` (not in git) was missing
in the server checkout of this commit; it was linked from the main checkout and the evaluation was run again in queue
X2 (`logs/queue_X2.steps_log.txt`: `exp12_evaluate rc=0 (37 min)`).

## Data (structure only; the CSV files are not in git, see `DATA_CHECKSUMS.txt` for sha256 and line counts)

| File | Rows | Columns |
|---|---|---|
| `8_real_error_pairs/real_pairs.csv` | 88 | finding_id, doc_id, model, family, edit, premise (article), hypothesis (erroneous summary), original_hypothesis (corrected summary), n_errors_in_summary, clean_original, fold |
| `8_real_error_pairs/real_folds.csv` | 207 | doc_id, fold (5 folds by article) |
| `6_verifier_retrain_balanced_errors/train_B2.csv` | 19,766 | premise, hypothesis, label, len_group, doc_id, source, error_types, method, original_hypothesis, index, premise_len, hypothesis_len, premise_bin, hypothesis_bin, stratify_key, neg_type, n_errors, summary_doc_id |
| `6_verifier_retrain_balanced_errors/validation_pairs.csv` | 972 | the same columns without summary_doc_id |

## Results (`tables/real_cv_summary.md`, per-item scores in `scores/`)

Every real item is scored by a model that did not train on its article. Intervals: bootstrap over articles.

| Measure | n | released encoder | LZS | LINJ | LRPI |
|---|---|---|---|---|---|
| real erroneous summaries flagged at 5% false alarms on faithful Injected | 333 | 0.183 [0.137, 0.236] | 0.012 | 0.177 [0.137, 0.219] | **0.360 [0.309, 0.414]** |
| the same at 10% false alarms | 333 | 0.249 | 0.036 | 0.273 | **0.508 [0.451, 0.567]** |
| the same at 5%, without the articles of the pairs | 204 | 0.162 [0.114, 0.212] | 0.020 | 0.186 | **0.333 [0.268, 0.400]** |
| real erroneous summaries flagged at 0.5 | 333 | 0.075 | 0.003 | 0.204 | 0.492 |
| pairs: erroneous below its correction by more than 0.05 | 88 | 0.011 | 0.000 | 0.102 | 0.102 |
| pairs: erroneous below its correction (any margin) | 88 | **0.625** | 0.273 | 0.375 | 0.398 |
| pairs: correction flagged at the 5% threshold, no other recorded error | 22 | 0.182 | 0.000 | 0.045 | **0.364** |
| pairs with NO article (control, should stay low) | 88 | 0.000 | 0.057 | 0.091 | 0.011 |
| faithful Injected flagged (benchmark sanity) | 639 | 0.005 | 0.014 | 0.063 | 0.077-0.103 |
| AUC Injected / Natural | | 0.995 / 0.996 | 0.789 / 0.915 | 0.998 / 0.994 | 0.997-0.999 / 0.995-0.997 |

Paired difference from the released verifier, erroneous below its correction by more than 0.05: LINJ +0.091
[+0.031, +0.159], LRPI +0.091 [+0.024, +0.163], LZS -0.011 [-0.037, 0.000].

## Conclusions

1. **The untrained LLM (LZS) is no verifier**: AUC 0.79 on Injected, 1.2% of real errors at 5% false alarms. All of
   what follows comes from the training.
2. **LRPI flags about twice as many real erroneous summaries as the released encoder at the same false-alarm rate on
   faithful Injected**: 36.0% [30.9, 41.4] against 18.3% [13.7, 23.6] at 5%, 50.8% against 24.9% at 10%; the
   intervals do not overlap. It holds without the articles of the pairs (33.3% against 16.2%), so it is not the real
   pairs of the same articles leaking through training. LINJ (no real pairs) stays at the released level (17.7%), so
   the gain comes from training on real errors, not from changing the model.
3. **The gain is not a better reading of the error.** On the 88 pairs, LRPI scores the erroneous summary below its own
   correction in 39.8% of pairs (any margin), less than the released encoder (62.5%); by more than 0.05 it is 10.2%
   against 1.1%. And at the same 5% threshold it flags 36.4% of the corrected summaries that have no other recorded
   error (22 items, wide interval), against 18.2% for the released encoder. The threshold is set on the
   faithful Injected benchmark summaries; on the real summaries the same threshold also flags twice as many
   corrected versions, so part of the gain is a generally lower score for these summaries, not only for their errors.
4. **Paper reading**: an open 1.7B Hebrew LLM trained with real pairs moves the real-error detection rate from 18% to
   36% at a fixed synthetic false-alarm rate, but it does not separate an erroneous summary from its correction
   better than the encoder. Report both numbers; do not present 36% as a closed gap. A larger base model
   (`LLM_BASE`) and more seeds are not run.

## Claims and their evidence

| Claim | File |
|---|---|
| all 7 models finished, times and steps | `logs/queue_L1.steps_log.txt`, `logs/queue_L2.steps_log.txt`, `training_logs/*.jsonl` |
| LINJ passed its gate | `training_logs/train_LINJ_foldall_seed42_log.txt` (`GATE PASSED`) |
| all numbers of the results table | `tables/real_cv_summary.md`, `tables/real_cv_results.csv` |
| per-item scores behind them | `scores/scores_*.jsonl` |
| out-of-memory cause of the first failure | `logs/first_attempt_before_gradient_checkpointing/L_debug.txt` |
| patch and the code that ran | `patch/llm_verifier_py_gradient_checkpointing.diff`, `code/` (identical to commit `90066bd` except the patched file) |
| adapter settings | `models/*/adapter_config.json`, `models/*/llm_verifier.json` |
| data used | `DATA_CHECKSUMS.txt` |
