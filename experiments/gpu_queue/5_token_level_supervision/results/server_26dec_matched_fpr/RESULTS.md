# Experiment 5, token-level supervision: real errors at a matched false-alarm rate (seed 42), 26 Dec

Follow-up promised in `../server_25dec/RESULTS.md`: rule 1 of the README (real errors judged at a matched false-alarm
rate) for `TK` and `TKPW` seed 42. Scored on CPU with `code/paper/results/eval/exp_real_errors_matched_fpr.py`
(63 min per model, `logs/queue_Z1.steps_log.txt`). Training, data and the other tests are in `../server_25dec/`.

## Result (333 real erroneous summaries)

| Threshold set on | false alarms | released | TK s42 | TKPW s42 |
|---|---|---|---|---|
| fixed threshold 0.5 (faithful Injected flagged) | - | 7.5% (0.5%) | 50.5% (23.5%) | 38.7% (16.3%) |
| all 639 faithful Injected | 1% | 9.9% | 7.8% | 6.0% |
| all 639 faithful Injected | 5% | 18.0% | 16.8% | 16.5% |
| all 639 faithful Injected | 10% | 24.9% | 28.8% | 26.1% |
| original references only (209) | 1% | 5.7% | 9.0% | 8.7% |
| original references only (209) | 5% | 11.1% | **24.0%** | 15.3% |
| original references only (209) | 10% | 17.1% | 30.9% | 24.6% |
| AUC, faithful Injected against real erroneous | - | 0.634 | 0.658 | 0.685 |

## Conclusions

| Claim | Evidence |
|---|---|
| The large share flagged at 0.5 (39-51%) is mostly a lower threshold: at the same 5% false-alarm rate on all faithful Injected summaries both models flag slightly fewer real errors than the released verifier (16.8% and 16.5% against 18.0%). | `eval/real_errors_matched_fpr_TK_seed42.txt`, `..._TKPW_seed42.txt` |
| When the threshold is set on the original reference summaries only, TK flags more than twice as many (24.0% against 11.1%) and TKPW somewhat more (15.3%). The two ways of setting the threshold disagree, so the result depends on which faithful summaries are taken as the reference. | same |
| Neither arm is a clear win at seed 42. Seeds 13 and 7 of both arms were started on 26 Dec at 08:34 (queues X1/X2) and will be committed with their matched scores. | next results folder of this experiment |

The CSV files in `eval/` hold one row per real erroneous summary without the text columns.
