# Dataset 7: the released verifier's training data without evaluation articles

Built on 23 Dec 2026 by `build_clean_released_dataset.py` from `../1_binary_verifier_RELEASED_041225/`.
Used by experiments 7 and 8 of `experiments/gpu_queue/`. The CSV files are not in git; rebuild them with the script
(it needs `paper/results/eval/real_error_summaries.csv`) or copy the folder to the server.

Removed from the training file: every row whose article (text compared after normalising whitespace) is in the 333
real erroneous summaries (453 rows, 74 articles), the benchmark's Injected part (18 rows, 6 articles) or the released
test split (6 rows, 3 articles): 471 rows, 2.6%. No training article is in dataset 6's held-out or validation pairs
(there were none). The validation file loses the same articles, the 75 held-out articles of dataset 6, and every
article still in the training file.

| File | Rows | Content |
|---|---|---|
| `train_CJ.csv` | 17,767 | joint: 7,767 Hebrew-article rows + 10,000 translated mFACT rows |
| `train_CI.csv` | 7,767 (4,499 unfaithful, 3,268 faithful; 1,490 articles) | Hebrew-article rows only |
| `train_CN.csv` | 10,000 (5,000 / 5,000) | translated rows only |
| `validation_CJ.csv` | 1,546 | 496 Hebrew-article + 1,050 translated |
| `validation_CI.csv` | 496 (344 unfaithful, 152 faithful) | Hebrew-article rows |
| `validation_CN.csv` | 1,050 (400 / 650) | translated rows |

Row order and columns are those of the released files. Checks: `python experiments/gpu_queue/validate_data.py`.
