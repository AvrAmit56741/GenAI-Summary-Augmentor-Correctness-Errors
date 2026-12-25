| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |
|---|---|---|---|---|---|---|
| clean_cj | 3 | 294 | 15.0-16.7% | 22.8-27.6% | 0.616 | 20.1-25.2% |
| clean_two_row | 3 | 294 | 20.1-20.7% | 27.6-35.0% | 0.666 | 22.4-27.2% |
| clean_swap | 3 | 294 | 11.6-15.6% | 17.0-25.5% | 0.607 | 22.1-24.8% |
| clean_robust | 3 | 294 | 14.3-18.4% | 20.4-26.2% | 0.606 | 22.4-25.2% |
| clean_robust_a | 3 | 294 | 7.8-19.7% | 20.7-30.3% | 0.621 | 21.1-23.8% |
| clean_robust_b | 3 | 294 | 15.3-19.0% | 21.4-26.2% | 0.621 | 20.1-24.1% |

The faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).
