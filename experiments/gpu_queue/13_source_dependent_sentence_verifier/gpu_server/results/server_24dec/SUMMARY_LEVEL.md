| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |
|---|---|---|---|---|---|---|
| four_row | 3 | 294 | 12.6-14.6% | 21.4-25.5% | 0.616 | 25.2-25.5% |
| two_row | 3 | 294 | 15.3-18.4% | 22.1-36.1% | 0.653 | 24.1-29.6% |
| two_row_ce | 3 | 294 | 9.5-20.7% | 22.8-26.5% | 0.659 | 21.4-25.9% |
| two_row_matched | 3 | 294 | 13.9-24.1% | 25.9-35.7% | 0.660 | 25.2-26.9% |
| no_margin | 3 | 294 | 7.5-14.3% | 15.3-19.7% | 0.609 | 25.9-26.5% |
| no_unrelated | 3 | 294 | 9.5-12.6% | 16.0-21.4% | 0.583 | 26.5-28.9% |
| clean_cj | 3 | 294 | 12.2-17.3% | 20.4-27.2% | 0.631 | 21.8-25.2% |
| nli_start | 3 | 294 | 12.6-15.3% | 17.3-29.3% | 0.596 | 23.5-25.9% |
| nli_start_two_row | 3 | 294 | 12.9-24.1% | 26.2-32.7% | 0.648 | 27.9-29.3% |
| four_row_fluent | 3 | 294 | 13.9-20.1% | 19.7-24.5% | 0.606 | 22.1-27.2% |
| fam_generic | 3 | 294 | 10.9-14.6% | 17.3-20.7% | 0.606 | 20.4-21.1% |
| fam_hebrew | 3 | 294 | 15.6-17.7% | 24.8-25.9% | 0.634 | 22.8-24.8% |
| fam_both | 3 | 294 | 14.3-18.7% | 19.7-25.5% | 0.601 | 23.5-24.5% |
| real_sent | 5 | 294 | 10.2% | 16.7% | 0.552 | 27.6% |
| real_both | 5 | 294 | 8.5% | 15.6% | 0.560 | 27.2% |

The faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).
