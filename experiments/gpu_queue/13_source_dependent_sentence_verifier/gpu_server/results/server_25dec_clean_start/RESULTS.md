# Experiment 13, night run of 25 Dec 2026: controls of the main model from the clean start

The paper's main model is `clean_cj`: four-row training started from the clean-data checkpoint (`verifier_CJ_seed42`,
experiment 8). Commits 20103fd and 90066bd added its own controls from the same start; this folder has all of them,
3 seeds each (42, 13, 7), 27 new runs plus the 3 `clean_cj` runs of 24 Dec (copied here so the tables compare like with
like). Code: the repository at 90066bd (`CODE_COMMIT.txt`, copy in `code/`). Earlier results: `../server_24dec/`.

## What was run

| Arm | Training data | Rows per item | What it tests | Queue, GPU |
|---|---|---|---|---|
| `clean_cj` | `evq_train.csv`, all families | four | main model (24 Dec) | M2 |
| `clean_two_row` | the same | two (no edited-evidence rows) | ablation of the four-row design | C1, RTX 6000 Ada |
| `clean_fam_generic` / `_hebrew` / `_both` | 400 quads + 500 pairs of one family set | four | which kind of injected error teaches what | C1, RTX 6000 Ada |
| `clean_fam_generic_two_row` / `clean_fam_hebrew_two_row` | as above | two | the 2x2: error kind x edited-evidence rows | C2, RTX 2080 Ti |
| `clean_swap` | `evq_train_swap.csv`: training data + 600 same-words items, all 6 kinds | four | does same-words training fix the role-swap test | C3, RTX 6000 Ada |
| `clean_swap_a` | + 300 same-words items, kinds agent_patient, negation, tense | four | transfer to the 3 kinds not trained on | C3 |
| `clean_swap_b` | + 300 same-words items, kinds direction_prefix, gender_pronoun, number | four | the other half | C3 |

Same-words items are template-made (no article text), built by `build_same_words_train.py`; the script checks that
they share no content word with the role-swap test (`content words shared with the role-swap test: []`, see
`logs/` and `DATA_CHECKSUMS.txt` for the file checksums and row counts: 10,547 / 10,247 / 10,247 rows).

Hyperparameters (all arms, `train.py` + `gpu_server/run.sh`): DictaBERT-based verifier initialised from
`verifier_CJ_seed42`; input = evidence (3 sentences) + sentence, max 512 tokens; AdamW, LR 1e-5, weight decay 0.01,
warm-up 200 steps then linear decay to 10%; loss = cross-entropy + pairwise margin 2.0, an unrelated-evidence row every
4th step; 3,000 steps, evaluation at step 0 and 3,000; seeds 42, 13, 7. Family arms: N_QUADS 400, N_PAIRS 500.
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (needed on the 11 GB 2080 Ti; peak 7.6 GB).

## Results (mean over 3 seeds; per-seed values in `runs/<arm>_seed<s>/log.jsonl`, last line)

| Arm | Two sources AUC (123 injected items) | Hebrew-specific edits | Role swap (48) | Real pairs AUC (92) | Real four-row (15) | One wrong word (200) |
|---|---|---|---|---|---|---|
| **clean_cj** | **0.90** | 0.84 | 0.69 | 0.63 | 0.70 | 0.83 |
| clean_two_row | 0.84 | 0.77 | 0.63 | 0.61 | 0.65 | 0.85 |
| clean_fam_generic | 0.83 | 0.66 | 0.75 | 0.57 | 0.64 | 0.66 |
| clean_fam_hebrew | 0.85 | 0.87 | 0.63 | 0.60 | 0.68 | 0.85 |
| clean_fam_both | 0.89 | 0.82 | 0.70 | 0.62 | 0.71 | 0.82 |
| clean_fam_generic_two_row | 0.78 | 0.62 | 0.61 | 0.56 | 0.58 | 0.67 |
| clean_fam_hebrew_two_row | 0.80 | 0.80 | 0.55 | 0.62 | 0.63 | 0.85 |
| clean_swap | 0.90 | 0.84 | **0.82** | 0.61 | 0.70 | 0.82 |
| clean_swap_a | 0.90 | 0.83 | 0.81 | 0.62 | 0.70 | 0.83 |
| clean_swap_b | 0.90 | 0.83 | 0.72 | 0.61 | 0.69 | 0.83 |

Full tables (flag rates, thresholds moved to 20% corrected flagged, by-family splits, one-wrong-word by kind, role swap
by kind): `RESULTS_TABLES.md`, written by `gpu_server/aggregate_arms.py runs/ results/real_pair_reading.json` (the
repository's own aggregation script, unchanged).

## Conclusions and the evidence for each

| # | Claim | Evidence |
|---|---|---|
| 1 | The four-row design helps from the clean start too: 0.90 vs 0.84 on two sources, 0.84 vs 0.77 on Hebrew-specific edits; seed ranges do not overlap (0.89-0.91 vs 0.83-0.85). | `RESULTS_TABLES.md` first table, rows clean_cj / clean_two_row; `runs/clean_cj_seed*/log.jsonl`, `runs/clean_two_row_seed*/log.jsonl` key `val_quads_distinct` |
| 2 | Hebrew-specific errors are learnt only from Hebrew-specific training data: generic-only training gives 0.66 on Hebrew-specific edits and 0.66 on one wrong word, against 0.87 / 0.85 with Hebrew-specific data. Generic edits (names, numbers, negation) are learnt by every arm (0.91-0.96). | `RESULTS_TABLES.md` second table (column "Hebrew-specific edits") and the one-wrong-word table; key `auc_hebrew_specific_edits`, `single_edit.all.auc` |
| 3 | The effect holds in both designs (the 2x2): generic -> Hebrew-specific edits 0.66 (four rows) / 0.62 (two rows); Hebrew -> 0.87 / 0.80. Four rows add about 0.04-0.07 in each family. | rows clean_fam_*; `runs/clean_fam_*_two_row_seed*/` |
| 4 | Same-words training fixes most of the role-swap weakness at no cost elsewhere: 0.69 -> 0.82, other columns unchanged (±0.02). | rows clean_cj / clean_swap; key `role_swap.all.two_sources_auc`; per kind in `RESULTS_TABLES.md` |
| 5 | It partly carries to kinds not trained on: `clean_swap_a` (test kinds gender_pronoun, direction_prefix, number unseen) 0.81; `clean_swap_b` (agent_patient, negation, tense unseen) 0.72, mainly because direction_prefix stays low (seed 42: 0.02, seed 13: 0.13). | `runs/clean_swap_a_seed*/`, `runs/clean_swap_b_seed*/log.jsonl` key `role_swap` by kind |
| 6 | None of these changes moves the real errors: real-pair AUC 0.56-0.63 for every arm, real four-row 0.58-0.71 (15 items, wide). The same wall as on 24 Dec. | `RESULTS_TABLES.md` columns "Pairs AUC", `real_four_row`; `runs/*/real_scores_step3000.csv` (ids and scores) |
| 7 | The evidence alone says little (0.56-0.61), so the models read the sentence against the evidence and do not judge the evidence by itself. | second table, column "Evidence alone" |

Limits: 3 seeds; the real-pair families are the authors' own reading with no human check; real four-row has 15 items.

## Run problems (all handled, nothing lost)

- 5 runs ended with rc=1 (`clean_fam_generic_s42`, `clean_fam_generic_two_row_s42` and `_s7`, `clean_swap_b_s42` and `_s13`):
  every test had been scored at step 3,000, and only removing the model folder failed on NFS ("Directory not empty").
  The folder was removed again and `done` marked by hand (NOTE line in `logs/queue_C1.steps_log.txt`).
- The cluster cancelled three preemptible GPU jobs during the night (05:30 and 07:45, "cancelled by root"); the
  encoder runs had all finished by then.

## Qwen3-8B `qwen_four_row` with gradient checkpointing: no result

On 24 Dec `qwen_four_row` ran out of memory on a 48 GB GPU (`../server_24dec/failed_runs/`). A server-only copy of
`train.py` adds gradient checkpointing behind `GRAD_CKPT=1` (two lines, `qwen_four_row_gradient_checkpointing_attempt/train_py_patch.diff`;
not in the repository). The 20-step smoke test passed (`smoke_qwen/`, loss 2.20 at step 20, 0.4 min). The seed-42 run
scored step 0 (two sources 0.76, untrained) and then did not reach its step-1,000 evaluation in 3.5
hours; without checkpointing 1,000 steps took 12 minutes. The GPU-memory log stops after 35 minutes at 19.0 GB
(`gpu_memory_MiB_every_15s.txt`). The job was cancelled by the cluster at 05:30, before the cause was found. Seeds 13
and 7 did not start. To do: a timed run with progress output on a non-preemptible GPU.

## Files

- `runs/<arm>_seed<s>/`: `log.jsonl` (all metrics at steps 0 and 3,000), `console.log`, score files (ids and
  probabilities only, no article text): real pairs, real sentences, faithful sentences, one wrong word, role swap, real four-row.
- `RESULTS_TABLES.md`: the aggregate tables. `DATA_CHECKSUMS.txt`: sha256 of the training and test files (the CSVs
  hold article text and stay out of the repository). `CODE_COMMIT.txt`, `code/`: the code that ran.
- `logs/`: queue logs C1, C2, C3, QG (steps, full console, launcher). `runner/`: the queue scripts and the tmux launcher.
- Model weights are not committed; they were deleted after scoring (`train()` removes them unless `KEEP_MODEL=1`).
