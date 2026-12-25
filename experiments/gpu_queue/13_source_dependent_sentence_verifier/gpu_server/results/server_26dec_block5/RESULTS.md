# Experiment 13, RUN_26DEC.md block 5: every table row on the new real-error sets (GPU server, 25 Dec)

Block 5 reruns each row of the paper's tables so that every row is scored on the second real-pair test (87 pairs) and on
the selected 81 errors, keeps the weights of the main model, and adds ten evidence sentences for the main model.

## What ran

| Runs | Count | Start checkpoint | Output |
|---|---|---|---|
| `clean_cj` with `KEEP_MODEL=1` (main model, weights kept on the server) | 3 seeds | clean checkpoint `verifier_CJ_seed42` | `runs_26dec/clean_cj_seed*` |
| `clean_fam_generic`, `clean_fam_hebrew`, `clean_fam_both`, `clean_fam_generic_two_row`, `clean_fam_hebrew_two_row` | 15 | clean checkpoint | `runs_26dec/` |
| `four_row`, `two_row` | 6 | released verifier | `runs_26dec/` |
| `nli_start`, `nli_start_two_row` | 6 | HebNLI encoder | `runs_26dec/` |
| NLI baselines (HEntailment, HebNLI, mDeBERTa-XNLI), scoring only | 3 | | `runs_26dec/base_*` |
| ten evidence sentences (`K=10 MAXLEN=1280`): data rebuilt and checked, then `clean_cj` | 3 seeds | clean checkpoint | `runs_k10/` |
| Qwen3-8B untrained (`qwen_zero`), scoring only | 1 | | `runs_26dec/qwen_zero` (first attempt out of memory, rerun with a patch, see below) |

Settings are those of `run.sh` (3,000 steps, evaluation at step 3,000, three seeds 42/13/7); every run took 6-7 min on
an RTX 4090 (ten sentences 10 min). Deviations from the guide:

- Data and outputs are `data_26dec` / `outputs_26dec`, the folders of the 26 Dec runs (the guide's default `data` folder
  predates the new tests).
- `clean_two_row` was not rerun: its 26 Dec runs (in `../server_26dec_runs/runs_26dec/`) were trained on this data and
  already score both new sets. The rebuilt tables include them.
- The earlier `clean_cj` outputs without weights were moved aside, not deleted (their results are in `../server_26dec_runs/`).
- `qwen_zero` first failed in 0 min with `torch.OutOfMemoryError` at `train.py` line 19: for scoring only, `train.py`
  still turned every trainable bf16 weight into fp32 (the whole 8B model), which does not fit 24 GB. A one-line server
  patch skips that conversion when `EVAL_ONLY=1` (`patch/train_py_qwen_zero_scoring_only.diff`; training is unchanged).
  The rerun took 9 min (`logs/queue_Y2*`) and the tables were rebuilt with it.

## Results (`RESULTS_26dec.md`, `RESULTS_k10.md`; means over 3 seeds, interval: bootstrap over pairs)

| Arm | First 92 pairs AUC | Second real pairs (87) AUC | Selected 81 AUC | Selected, newer LLMs | Two sources AUC |
|---|---|---|---|---|---|
| clean_cj (main) | 0.62 | 0.598 | 0.639 [0.57, 0.71] | 0.64 | 0.89-0.90 |
| clean_cj, ten sentences | 0.62 | 0.597 | 0.644 [0.58, 0.71] | 0.65 | 0.90-0.91 |
| clean_two_row | 0.61 | 0.611 | 0.640 | 0.68 | 0.83-0.84 |
| clean_fam_generic | 0.56 | 0.534 | 0.564 [0.51, 0.61] | 0.53 | 0.82-0.84 |
| clean_fam_hebrew | 0.61 | 0.596 | 0.635 | 0.70 | 0.84-0.85 |
| clean_fam_both | 0.61 | 0.582 | 0.627 | 0.64 | 0.87-0.89 |
| four_row (released start) | 0.61 | 0.615 | 0.640 | 0.64 | 0.88-0.91 |
| two_row (released start) | 0.63 | 0.630 | 0.638 | 0.68 | 0.82-0.84 |
| nli_start | 0.63 | 0.616 | **0.688 [0.62, 0.75]** | 0.66 | 0.91-0.92 |
| nli_start_two_row | 0.64 | 0.633 | **0.690 [0.62, 0.75]** | 0.72 | 0.85 |
| Qwen3-8B, untrained | 0.61 | 0.565 | 0.594 [0.54, 0.65] | 0.53 | 0.75 |
| NLI baselines, untrained | 0.51-0.53 | not scored by the baseline script | | | 0.58-0.63 |

Reference in RUN_26DEC.md (OpenRouter, same three-sentence input, selected 81): GPT-5.4-mini 0.67, GPT-5.4 0.71, GPT-5.4 with the whole article 0.81.

## Conclusions

1. **No arm closes the real-error gap.** On the selected 81 every trained arm scores 0.56-0.69; the best local models
   (`nli_start`, `nli_start_two_row`, 0.69) are close to GPT-5.4 on the same input (0.71) and well below GPT-5.4 with the whole article (0.81).
2. **Ten evidence sentences add nothing** over three (selected 0.644 against 0.639, second pairs 0.597 against 0.598).
3. **The Hebrew-specific part of the injected data carries the real-error signal:** generic-only training drops to
   0.56 on the selected set and 0.53 on the second pairs; Hebrew-only and both stay at 0.63-0.64.
4. **Starting from an NLI encoder is the best start** on the selected set (0.69 against 0.64 for the clean and released
   starts) and keeps the highest role-swap scores (0.98-0.99), but its intervals overlap the main model's.
5. The untrained NLI models are at chance on real pairs (0.51-0.53). Untrained Qwen3-8B on the same input is right on
   every role-swap item (1.00) but weak on real errors (selected 0.594, second pairs 0.565), below every trained arm except the two generic-only arms.

## Evidence

| Claim | File |
|---|---|
| all tables (every row, every test) | `RESULTS_26dec.md`, `RESULTS_k10.md`, `SCOPE_*.md`, `SUMMARY_LEVEL_*.md` |
| per-run logs and per-item scores (ids and probabilities) | `runs_26dec/<run>/`, `runs_k10/<run>/` (`log.jsonl`, `console.log`, `*_step3000.csv`) |
| main-model weights kept on the server | `runs_26dec/clean_cj_seed*/MODEL_FILES_ON_SERVER.txt` |
| ten-sentence data passed its checks | `logs/prepare_k10_log.txt` |
| data | `DATA_CHECKSUMS_AND_COLUMNS_data_26dec.txt`, `DATA_CHECKSUMS_AND_COLUMNS_data_k10.txt` |
| run order, durations, exit codes | `logs/queue_B1*`, `logs/queue_B2*`, `logs/queue_B3*`, `runner/exp13_block5_tasks.sh` |
| Qwen rerun and patch | `runs_26dec/qwen_zero/`, `logs/queue_Y2*`, `patch/` |
| code as run | `code/` (public `train.py`), `CODE_COMMIT.txt` |
| software | `ENVIRONMENT.txt` |
