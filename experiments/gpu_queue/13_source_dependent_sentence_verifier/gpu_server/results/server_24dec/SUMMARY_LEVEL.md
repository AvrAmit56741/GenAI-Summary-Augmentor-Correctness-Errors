| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |
|---|---|---|---|---|---|---|
| four_row | 3 | 294 | 15.6-20.4% | 22.1-26.5% | 0.612 | 25.5-26.9% |
| two_row | 3 | 294 | 16.0-18.7% | 21.8-29.6% | 0.654 | 24.1-30.6% |
| clean_cj | 1 | 294 | 19.7-19.7% | 27.6-27.6% | 0.624 | 20.7-20.7% |

The faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).
