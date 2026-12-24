| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |
|---|---|---|---|---|---|---|
| four_row | 3 | 294 | 15.6-20.4% | 22.1-26.5% | 0.612 | 25.5-26.9% |
| two_row | 3 | 294 | 16.0-18.7% | 21.8-29.6% | 0.654 | 24.1-30.6% |
| two_row_ce | 1 | 294 | 20.7-20.7% | 26.5-26.5% | 0.653 | 23.1-23.1% |
| two_row_matched | 1 | 294 | 13.9-13.9% | 25.9-25.9% | 0.641 | 25.2-25.2% |
| no_margin | 1 | 294 | 7.5-7.5% | 15.3-15.3% | 0.593 | 25.9-25.9% |
| clean_cj | 3 | 294 | 13.6-19.7% | 22.1-28.2% | 0.625 | 20.7-25.2% |
| fam_generic | 2 | 294 | 10.9-11.9% | 17.3-19.0% | 0.602 | 20.4-20.7% |
| fam_hebrew | 2 | 294 | 15.6-17.0% | 24.8-25.9% | 0.632 | 22.8-23.1% |
| fam_both | 2 | 294 | 14.3-17.3% | 19.7-24.5% | 0.594 | 23.5-23.8% |
| real_sent | 3 | 176 | 15.3% | 21.6% | 0.575 | 27.3% |
| real_both | 2 | 115 | 7.0% | 15.7% | 0.554 | 25.2% |

The faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).
