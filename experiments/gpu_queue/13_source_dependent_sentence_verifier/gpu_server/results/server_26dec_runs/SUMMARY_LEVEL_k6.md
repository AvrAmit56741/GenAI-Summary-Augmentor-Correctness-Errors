| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |
|---|---|---|---|---|---|---|
| clean_cj | 3 | 294 | 12.2-19.0% | 19.7-27.2% | 0.645 | 20.1-22.1% |
| clean_two_row | 3 | 294 | 14.6-20.1% | 27.9-40.1% | 0.669 | 25.9-27.9% |
| clean_robust | 3 | 294 | 13.3-19.7% | 23.5-28.2% | 0.653 | 21.8-24.5% |

The faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).
