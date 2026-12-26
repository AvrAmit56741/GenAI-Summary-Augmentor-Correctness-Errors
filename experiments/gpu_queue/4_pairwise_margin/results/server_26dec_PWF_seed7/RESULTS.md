# Experiment 4, pairwise margin: PWF seed 7 (third seed), GPU server, 25-26 Dec

Seeds 42 and 13 are in `../server_24dec/` and `../server_25dec/`. This folder adds seed 7, so `PWF` now has the three
seeds the README asks for. The tables in `tables/` hold all three seeds.

## Setup

| Item | Value |
|---|---|
| Start model | the released verifier (`NLI-hebrew-binary-correctness-metric`, NeoBERT encoder) |
| Algorithm | `code/experiments/verifier_ablation_morph_vs_generic/pilot/pairwise_margin_run.py`: per training pair, cross-entropy on (article, faithful), (article, copy), (other article, faithful), one Natural row and a dense negative every 4th step, plus the margin max(0, 2 - (z(faithful) - z(copy))), plus cross-entropy on one more faithful summary (the `F` of `PWF`) |
| Data | `6_verifier_retrain_balanced_errors/train_B2.csv` (4,000 pairs, one to four errors), selection on `validation_pairs.csv` (400 pairs), `eval_balanced_heldout.csv` read only by the evaluation. Checksums and columns: `DATA_CHECKSUMS_AND_COLUMNS.txt` |
| Hyperparameters | 3 epochs, learning rate 1e-5, warm-up 10% then linear decay, weight decay 0.01, gradient accumulation 4, gradient clipping 1.0, max length 4096, selection every 1,000 steps by paired AUC, seed 7 |
| Hardware and time | RTX 6000 Ada 48 GB: 202 min training, 11 min evaluation, 1 min matched scoring (`logs/queue_W3.steps_log.txt`) |
| Training curve | `training_logs/PWF_seed7.jsonl`, `training_logs/train_PWF_seed7_log.txt` |

## Acceptance tests (`tables/acceptance_results.csv`)

| Test | Target | released | PWF s42 | PWF s13 | PWF s7 |
|---|---|---|---|---|---|
| Benchmark AUC, Injected / Natural | at least 0.98 | 0.995 / 0.995 | 0.999 / 0.996 | 0.999 / 0.996 | 0.999 / 0.996 |
| Flagged at one edit, 5% false alarms | at least 0.50 | 0.179 | 0.538 pass | 0.541 pass | 0.522 pass |
| Same summary, two sources (AUC) | at least 0.75 | 0.556 | 0.631 | 0.621 | 0.632 |
| Injected AUC with the wrong article | near 0.5 | 0.960 | 0.932 | 0.859 | 0.899 |
| Injected AUC with no article | reported | 0.946 | 0.955 | 0.896 | 0.838 |
| False alarms on faithful Injected (0.5) | at most 0.05 | 0.005 | 0.041 pass | 0.103 | 0.083 |
| Real erroneous flagged at 0.5, all 333 | reported | 0.075 | 0.228 | 0.291 | 0.294 |
| Held-out pairs, copy below its original by > 0.05 (1-4 errors) | above released | 0.514 | 0.725 | 0.722 | 0.741 |
| same, one error | reported | 0.332 | 0.573 | 0.591 | 0.594 |
| same, one error, Hebrew-specific | reported | 0.093 | 0.359 | 0.417 | 0.421 |
| Paired AUC, 1-4 errors | reported | 0.799 | 0.901 | 0.894 | 0.894 |

## Real errors at a matched false-alarm rate (rule 1)

`eval/real_errors_matched_fpr_PWF_seed7.txt`; seeds 42 and 13 from the earlier folders. 333 real erroneous summaries.

| Threshold set on | false alarms | released | PWF s42 | PWF s13 | PWF s7 | PWF mean |
|---|---|---|---|---|---|---|
| all 639 faithful Injected | 5% | 18.0% | 27.3% | 20.7% | 24.6% | **24.2%** |
| original references only (209) | 5% | 11.1% | 19.2% | 18.0% | 22.8% | **20.0%** |
| all 639 faithful Injected (seed 7) | 1% / 10% | 9.9% / 24.9% | | | 11.7% / 32.1% | |

## Conclusions

| Claim | Evidence |
|---|---|
| `PWF` passes the one-edit test on all three seeds (0.52-0.54, target 0.50; released 0.18). TK, TKPW (experiment 5) and CPWF (experiment 6) also pass it, but on seed 42 only so far. | acceptance table |
| At the same 5% false-alarm rate, all three seeds flag more of the 333 real erroneous summaries than the released verifier (20.7-27.3%, mean 24.2%, against 18.0%), and more again when the threshold is set on the original references (18.0-22.8% against 11.1%). | `eval/real_errors_matched_fpr_PWF_seed7.txt` and the files of seeds 42 and 13 |
| The gain is moderate and the matched-rate script gives no interval: about +6 points of 333 summaries (about 20 summaries) on the mean; seed 13 is +2.7 points only. Read it as a consistent direction, not yet a significant result. | same |
| It still fails the two-sources test (0.62-0.63) and two of three seeds have more than 5% false alarms at 0.5; the article is used only partly (wrong article 0.86-0.93). | acceptance table |

For the paper: the pairwise margin with faithful replay, started from the released verifier, is the one recipe whose
gain on injected pairs also shows on real errors at a matched false-alarm rate on three seeds.

## Files

`tables/` (all models scored in this copy, including PW and the other experiment-4 rows), `scores/` (per-item scores
of all PWF seeds and the released verifier), `eval/` (seed 7 evaluation files; CSV files without the text columns),
`models/verifier_PWF_seed7/` (configuration, results, file list; weights stay on the server), `training_logs/`,
`logs/` and `runner/` (queues W1-W3 that ran the backlog of 25-26 Dec), `code/`, `ENVIRONMENT.txt`, `CODE_COMMIT.txt`.
