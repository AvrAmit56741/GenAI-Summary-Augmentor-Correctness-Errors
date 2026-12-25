# Experiment 13 on the GPU server, 25 Dec: `qwen_four_row`, Qwen3-8B trained with the four-row method (3 seeds)

On 24 Dec all three seeds ran out of memory on a 48 GB GPU (`server_24dec/RESULTS.md`, `failed_runs/`); the
gradient-checkpointing attempt of the night of 24-25 Dec gave no result (`server_25dec_clean_start/qwen_four_row_gradient_checkpointing_attempt/`).
This folder holds the first complete runs: seeds 42, 13 and 7, 3,000 steps each, with every test of the commit they ran at.

## What was trained

| | |
|---|---|
| Code | `train.py` and `gpu_server/run.sh` of commit `0dea559` (`patch/BASED_ON.txt`) with two server-only additions (`patch/train_py_gradient_checkpointing_and_progress.diff`): `GRAD_CKPT=1` turns on gradient checkpointing (same computation, less memory), `PROGRESS=100` prints time and peak memory every 100 steps |
| Base model | `Qwen/Qwen3-8B`, bfloat16, used as a yes/no reader: score = softmax over the logits of the answer tokens yes / no at the last position |
| Adapters | LoRA r=16, alpha 32, dropout 0.05, on q, k, v, o, gate, up and down projections; base weights frozen |
| Training | arm `qwen_four_row` of `run.sh`: four rows per item (sentence and its edited copy, against the evidence and its counterfactual copy), cross-entropy + ranking margin 2.0 between rows, unrelated-evidence rows every 4th step; AdamW lr 5e-5, weight decay 0.01, 200 warm-up steps then linear decay to 10%; 3,000 steps; evaluation at steps 0, 1,000, 2,000, 3,000; input limit 512 tokens; seeds 42, 13, 7 |
| Data | `gpu_server/data/` of 25 Dec (three evidence sentences); sha256 and line counts in `DATA_CHECKSUMS.txt` |
| Hardware | one NVIDIA L40S (48 GB); peak memory 18.6-18.9 GB with checkpointing (`runs/*/console.log`, `progress step 3000 ... gpu_GB`) |
| Time | 68, 59 and 58 minutes (`logs/queue_QS3.steps_log.txt`); a 300-step timing test before them took 8 minutes (`logs/queue_QT2.*`) |
| Environment | `ENVIRONMENT.txt`: python 3.10.16, torch 2.6.0+cu124, transformers 4.56.2, peft 0.21.3 |

## Results (step 3,000; `runs/qwen_four_row_seed*/log.jsonl`, last line)

| Seed | Two sources AUC | name/number/negation edits | Hebrew-specific edits | Evidence alone | Role swap AUC | Real two-sources AUC | Real pairs AUC | Real err / corr flagged | One wrong word AUC |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 0.892 | 0.962 | 0.787 | 0.512 | 0.984 | 0.765 | 0.635 | 48% / 26% | 0.775 |
| 13 | 0.891 | 0.961 | 0.790 | 0.517 | 0.999 | 0.806 | 0.662 | 40% / 24% | 0.780 |
| 7 | 0.888 | 0.957 | 0.810 | 0.540 | 0.998 | 0.774 | 0.652 | 46% / 32% | 0.792 |
| **mean** | **0.890** | 0.960 | **0.796** | 0.523 | **0.994** | **0.782** | **0.650** | 45% / 27% | **0.782** |

Beside the encoder arms of the same tests (the 24 Dec table, three seeds each):

| Arm | Two sources | Hebrew-specific | Role swap | Real pairs AUC | Real two-sources | One wrong word |
|---|---|---|---|---|---|---|
| Qwen3-8B as it is (`qwen_zero`, 24 Dec) | 0.74 | 0.65 | 1.00 | 0.62 | 0.69 | 0.65 |
| encoder `four_row` (24 Dec) | 0.89-0.92 | 0.86 | 0.68 | 0.61 | 0.68 | 0.83 |
| encoder `clean_cj` (24 Dec) | 0.89-0.91 | 0.84 | 0.69 | 0.63 | 0.70 | 0.83 |
| **`qwen_four_row` (this run)** | 0.89 | 0.80 | **0.99** | 0.65 | **0.78** | 0.78 |

Paired bootstrap over the same 92 real pairs (`comparison/paired_bootstrap_real_pairs.py`, output in
`comparison/paired_bootstrap_real_pairs_output.txt`): Qwen 0.649 [0.603, 0.700]; minus encoder `four_row` +0.040
[-0.012, +0.092]; minus `clean_cj` +0.023 [-0.023, +0.070].

## Conclusions

1. **The method trains an 8B LLM as well as the encoder on the main measure**: two-sources AUC 0.89 on every seed
   (untrained Qwen 0.74), and the evidence-alone probe stays at 0.51-0.54, so the edit in the evidence leaves no trace
   the model could use without the sentence.
2. **It is better where the encoder fails on structure**: role swap 0.99 (encoder 0.68-0.69) and the real
   two-sources test 0.78 (encoder 0.68-0.70). Untrained Qwen is already at 1.00 on role swap, so this comes from the
   LLM, and training keeps it.
3. **It is worse on Hebrew morphology**: Hebrew-specific edits 0.80 against 0.84-0.86, and one wrong word 0.78
   against 0.83. A multilingual LLM reads Hebrew word forms less well than a Hebrew encoder.
4. **Real errors: no clear gain.** 0.650 against 0.61-0.63, and the paired intervals include zero. The LLM does not
   close the real-error gap either; it is a second model that fails in different places (structure against
   morphology).

## Claims and their evidence

| Claim | File |
|---|---|
| per-seed numbers | `runs/qwen_four_row_seed*/log.jsonl` (last line, step 3000) |
| per-item scores | `runs/*/real_scores_step*.csv`, `role_swap_step3000.csv`, `real_four_row_step3000.csv`, `single_edit_step3000.csv`, `faithful_sent_step3000.csv` |
| memory and checkpointing on | `runs/*/console.log` |
| run times, return codes | `logs/queue_QS3.steps_log.txt`, `logs/queue_QT2.steps_log.txt` |
| encoder comparison rows | `../server_24dec/RESULTS.md`, `../server_25dec_clean_start/RESULTS.md` |
| paired difference | `comparison/paired_bootstrap_real_pairs_output.txt` |
| code that ran | commit `0dea559` + `patch/train_py_gradient_checkpointing_and_progress.diff` |
