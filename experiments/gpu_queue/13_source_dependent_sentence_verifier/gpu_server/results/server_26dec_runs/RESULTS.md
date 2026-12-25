# Experiment 13 on the GPU server: the runs of `RUN_26DEC.md` (39 runs, 25 Dec 12:00-15:05)

All 39 runs of `gpu_server/RUN_26DEC.md` finished (return code 0, no manual fix): 9 with six evidence sentences
(`K=6`) and 30 with three. The tables were rebuilt after commit `d4e4c21` (the selected real pairs) from the per-pair
files; no run was repeated for it. Code: the runs trained at commit `65a3723`; the tables and the data check were
rebuilt at `d4e4c21` (`CODE_COMMIT.txt`), which changes only `aggregate_arms.py`, `validate_data.py`, `RUN_26DEC.md`
and adds `real_pairs_selected.csv` (`git diff --stat 65a3723 d4e4c21`). Every file in `code/` is identical to `d4e4c21`.

## What was run

All runs start from the clean checkpoint (`CLEAN` = experiment 8 `verifier_CJ_seed42`, the whole-summary model that
never saw the real-error articles), seeds 42, 13 and 7, 3,000 steps, the settings of `clean_cj` (`gpu_server/run.sh`,
`train.py`: encoder `dicta-il/neodictabert` architecture, four-row items, cross-entropy + ranking margin 2.0, AdamW lr
1e-5, 200 warm-up steps then linear decay, input limit 512 tokens or 768 with `K=6`).

| Runs | Folder | Arms (3 seeds each) | Question of `RUN_26DEC.md` |
|---|---|---|---|
| 9 | `runs_k6/` | `clean_cj`, `clean_two_row`, `clean_robust` with six evidence sentences, `K=6 MAXLEN=768` | 1: does more evidence help on real errors? |
| 9 | `runs_26dec/` | `clean_robust` (all four kinds of misleading-overlap training items), `clean_robust_a` (gender and number only), `clean_robust_b` (tense and negation only) | 2: is the two-sources result word matching? |
| 9 | `runs_26dec/` | `clean_without_gender`, `clean_without_tense`, `clean_without_root`: as `clean_fam_both`, with no training row of the named families (`console.log`: `family set without:... four-row items 400 two-row items 500`) | 4: does Hebrew-specific training carry over to a family never seen? |
| 12 | `runs_26dec/` | `clean_cj`, `clean_two_row`, `clean_swap`, on the new three-sentence data, so every arm is compared on the same build | controls |

Every run also scores question 3 (the second real-pair test, 87 pairs) and the selected real pairs (81).

Hardware: two RTX 4090 and one RTX 2080 Ti (queue M7 joined at 13:49 and took only three-sentence runs), sharing one
task list (`runner/exp13_26dec_tasks.sh`, `logs/queue_M5*`, `M6*`, `M7*`). 6 to 10 minutes per run.

## Data (CSV files not in git; sha256 and line counts in `DATA_CHECKSUMS_data_k6.txt`, `DATA_CHECKSUMS_data_26dec.txt`)

Built on the server with `./run.sh prepare`; both folders pass the 24 checks of `validate_data.py`
(`logs/reaggregate_after_d4e4c21/validate_24checks.txt`: "24 of 24 checks passed"; median evidence 742 characters
with K=6, 351 with K=3).

| File | Rows | Columns |
|---|---|---|
| `evq_train.csv` (and `_robust`, `_robust_a`, `_robust_b`, `_swap`, `_swap_a`, `_swap_b`) | 9,947 (10,247-10,871) | pid, doc_id, s_plus (supported sentence), s_minus (its edited copy), E (evidence), E_minus (edited evidence), fold, fid, family, k, E_cf (counterfactual evidence) |
| `evq_validation.csv` / `evq_real_pairs.csv` | 1,026 / 92 | the same columns |
| `misleading_overlap_test.csv`, `role_swap_test.csv` | 48 each | kind, E, E_cf, s_plus, s_minus |
| `real_new_test.csv` (second real pairs) | 87 | finding_id, doc_id, group, model, family, s_plus, s_minus, E, E_minus |
| `real_four_row_test.csv` | 15 (20 with K=6) | fid, doc_id, fold, family, E, E_cf, s_plus, s_minus, n_spans |
| `single_edit_test.csv` (one wrong word) | 200 | unit_id, kind, s_plus, s_minus, E, E_minus |
| `real_sent_test.csv` / `faithful_sent_test.csv` | 5,531 / 1,962 | sid, doc_id, group, sentence, finding_id, y, E / sid, sentence, E |
| `real_folds.csv`, `real_pairs_articles.csv` | 207 / 92 | doc_id, fold / fid, doc_id, fold, family, s_plus, s_minus, premise |

## Results

Full tables: `RESULTS_k6.md`, `RESULTS_26dec.md` (by kind, by family, role swap, misleading overlap, second and
selected real pairs), `SCOPE_*.md` (real pairs by kind of error), `SUMMARY_LEVEL_*.md` (whole summaries).

### 1. Six evidence sentences (`clean_cj`, same-day three-sentence runs as the reference)

| Seed | Real pairs AUC, K=6 / K=3 | Difference | Two sources, K=6 / K=3 | Second real pairs, K=6 / K=3 |
|---|---|---|---|---|
| 42 | 0.641 / 0.611 | +0.030 | 0.906 / 0.904 | 0.628 / 0.594 |
| 13 | 0.650 / 0.631 | +0.019 | 0.889 / 0.913 | 0.618 / 0.593 |
| 7 | 0.662 / 0.602 | +0.060 | 0.898 / 0.908 | 0.598 / 0.592 |
| mean | 0.65 / 0.61 | +0.036 | 0.90 / 0.91 | 0.614 / 0.593 |

Also with six sentences: corrected sentences flagged 22% against 32%, selected real pairs 0.649 [0.58, 0.71] against
0.636 [0.57, 0.70], one wrong word unchanged (0.82). The same rise appears for `clean_two_row` (+0.006, +0.026,
+0.046) and `clean_robust` (+0.023, +0.027, +0.035).

**Reading (rule 1 of `RUN_26DEC.md`)**: the rule needs +0.02 on all three seeds and a two-sources fall of at most
0.02. Seed 13 misses both narrowly (+0.019; two sources -0.024). The direction is the same on all 9 seed pairs of
the three arms, with a mean of about +0.03, and false flags on corrected sentences fall. Six sentences help a little;
by the stated rule it is not adopted, and the paper can report it as a consistent small gain (about 0.03), not as the
fix of the real-error gap (still 0.65).

### 2. Word matching: the misleading-overlap control (three sentences; K=6 in brackets)

| Arm | Misleading overlap AUC / reverses | Role swap AUC / reverses | Two sources | Real pairs | One wrong word |
|---|---|---|---|---|---|
| `clean_cj` | 0.66 / 45% (0.52 / 44%) | 0.72 / 57% (0.66 / 44%) | 0.90-0.91 | 0.61 | 0.82 |
| `clean_robust` | **0.99 / 97%** (0.98 / 97%) | **0.94 / 98%** (0.93 / 90%) | 0.90-0.91 | 0.61 | 0.83 |
| `clean_robust_a` (gender, number) | 0.84 / 62% | 0.88 / 90% | 0.90-0.91 | 0.62 | 0.82 |
| `clean_robust_b` (tense, negation) | 0.98 / 98% | 0.93 / 96% | 0.89-0.91 | 0.62 | 0.83 |

Kinds not trained on: `_a` reaches tense 0.71 / 42% and negation 0.51 / 8%; `_b` reaches gender 0.97 / 94% and
number 1.00 / 100%.

**Reading (rule 2)**: without control items the model follows word overlap (misleading overlap 0.52-0.66, at or
near chance). 324 template items fix it (0.98-0.99) and change nothing else (two sources, real pairs and one wrong
word within 0.01). So `clean_robust` meets the rule to become the main model. Carry-over to unseen kinds is uneven:
from tense and negation to gender and number it is complete; from gender and number to tense it is partial, and to
negation it is none.

### 3. Other real errors and the newer LLMs (three sentences)

Second real-pair test (87 pairs): AUC 0.570-0.611 for every arm, against 0.60-0.62 on the first 92 pairs; newer LLMs
0.61-0.66, older 0.53-0.57. Selected real pairs (81, chosen by reading): 0.626-0.649, intervals about ±0.07, no arm
apart from the others.

**Reading (rule 3)**: within about 0.03 of the first real pairs, and not lower on the newer LLMs, so the real-error
level does not depend on the first 88 pairs or on the older LLMs. It is also the same for every arm: none of these
training changes moves the real-error AUC beyond about 0.6-0.65.

### 4. Held-out Hebrew-specific families (one wrong word, share of the edited / the faithful sentences flagged)

| Held-out kind | never saw any Hebrew-specific family (`clean_fam_generic`, 25 Dec) | trained without this family | trained with it (`clean_fam_both`, 25 Dec) |
|---|---|---|---|
| gender | 13 / 9 | `clean_without_gender`: **57 / 16** | 70 / 10 |
| tense | 6 / 6 | `clean_without_tense`: **19 / 17** | 74 / 22 |
| root pattern | 20 / 8 | `clean_without_root`: **51 / 12** | 45 / 5 |

The `clean_fam_*` rows are from `../server_25dec_clean_start/RESULTS_TABLES.md`; `single_edit_test.csv` of the 26 Dec
three-sentence build has the same sha256 as the 25 Dec build (`DATA_CHECKSUMS_data_26dec.txt`,
`../server_25dec_qwen_four_row/DATA_CHECKSUMS.txt`).

**Reading (rule 4)**: it depends on the family. Gender carries over most of the way (57% against 13% and 70%), and
root pattern fully (51% against 45%). Tense does not: 19% edited against 17% faithful is no detection. So Hebrew
tense errors have to be injected to be learned. Leaving out the root family also lowers letter swaps (51% against
79-81%), so the two families share something. Real pairs and two sources barely move (0.60-0.61, 0.88-0.90).

### Controls

- `clean_two_row` repeats the four-row effect on the new data: two sources 0.83-0.84 against 0.90-0.91, Hebrew-specific
  edits 0.76 against 0.84; with K=6: 0.84-0.87 against 0.89-0.91.
- `clean_swap` (role-swap training items, run again on the new data): role swap 0.88 / 90%, misleading overlap
  0.83 / 65%. The misleading-overlap items train that test better (0.99).

## Conclusions for the paper

1. **Word matching is ruled out as the explanation of the two-sources result**, if the control items are in training:
   `clean_robust` passes the misleading-overlap test (0.99) and the role-swap test (0.94) with no cost elsewhere. It
   is the candidate main model by rule 2 of the run guide.
2. **The real-error level is about 0.6-0.65 AUC for every training variant**, on the first, second and selected real
   pairs. Six evidence sentences add a consistent but small +0.03 that does not meet the stated rule. The real-error
   gap is not closed by any run of this batch.
3. **Hebrew-specific training carries over to some unseen families (gender, root pattern) but not to tense**, which
   supports injecting every family, not a few.

## Claims and their evidence

| Claim | File |
|---|---|
| 39 runs, return codes, times | `logs/queue_M5.steps_log.txt`, `logs/queue_M6.steps_log.txt`, `logs/queue_M7.steps_log.txt` |
| per-seed numbers (sections 1 and 4) | `runs_*/<arm>_seed<k>/log.jsonl`, last line: `real_all.auc`, `val_quads_distinct.same_sentence_two_sources_auc`, `real_new.all.auc`, `single_edit` |
| arm-level tables | `RESULTS_k6.md`, `RESULTS_26dec.md`, `SCOPE_*.md`, `SUMMARY_LEVEL_*.md` |
| per-item scores | `runs_*/*/*_step3000.csv` (and `real_scores_step0.csv`) |
| 24 data checks passed | `logs/reaggregate_after_d4e4c21/validate_24checks.txt` |
| tables rebuilt after `d4e4c21` | `logs/reaggregate_after_d4e4c21/aggregate_k6.txt`, `aggregate_26dec.txt` |
| held-out family sets | `runs_26dec/clean_without_*_seed*/console.log` |
| data used | `DATA_CHECKSUMS_data_k6.txt`, `DATA_CHECKSUMS_data_26dec.txt` |
| code that ran | commit `65a3723` for training; `code/` and `CODE_COMMIT.txt` (`d4e4c21`) for the tables; `runner/` |
