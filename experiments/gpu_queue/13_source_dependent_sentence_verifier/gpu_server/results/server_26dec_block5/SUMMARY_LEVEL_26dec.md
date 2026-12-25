| Arm | Runs | Real summaries | Flagged at 5% false alarms | at 10% | AUC faithful against erroneous summaries | Lowest sentence holds the error |
|---|---|---|---|---|---|---|
| four_row | 3 | 294 | 9.9-16.3% | 18.4-24.1% | 0.601 | 24.8-25.5% |
| two_row | 3 | 294 | 20.4-24.8% | 29.9-36.7% | 0.674 | 23.1-26.9% |
| clean_cj | 3 | 294 | 14.3-15.6% | 22.1-27.2% | 0.616 | 21.8-23.5% |
| clean_two_row | 3 | 294 | 20.1-20.7% | 27.6-35.0% | 0.666 | 22.4-27.2% |
| clean_swap | 3 | 294 | 11.6-15.6% | 17.0-25.5% | 0.607 | 22.1-24.8% |
| clean_robust | 3 | 294 | 14.3-18.4% | 20.4-26.2% | 0.606 | 22.4-25.2% |
| clean_robust_a | 3 | 294 | 7.8-19.7% | 20.7-30.3% | 0.621 | 21.1-23.8% |
| clean_robust_b | 3 | 294 | 15.3-19.0% | 21.4-26.2% | 0.621 | 20.1-24.1% |
| clean_fam_generic_two_row | 3 | 294 | 10.2-24.1% | 18.0-32.3% | 0.663 | 17.7-21.8% |
| clean_fam_hebrew_two_row | 3 | 294 | 20.1-28.9% | 28.9-34.7% | 0.665 | 26.2-27.9% |
| clean_fam_generic | 3 | 294 | 10.9-12.6% | 17.0-20.1% | 0.617 | 19.4-21.8% |
| clean_fam_hebrew | 3 | 294 | 20.1-25.9% | 28.2-38.1% | 0.647 | 21.4-23.8% |
| clean_fam_both | 3 | 294 | 16.0-17.0% | 24.1-27.6% | 0.635 | 20.1-23.5% |
| nli_start | 3 | 294 | 5.8-13.9% | 16.0-27.2% | 0.594 | 24.1-24.5% |
| nli_start_two_row | 3 | 294 | 18.7-24.1% | 29.6-35.4% | 0.657 | 28.2-28.6% |

The faithful summaries are human reference summaries and the real ones are LLM summaries, so part of the difference can come from style. The real summaries are those of real_sent_test.csv (it may include summaries from before the screening).
