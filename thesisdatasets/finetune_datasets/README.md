# Fine-tuning datasets of the MorphEvalHeb classifiers

The exact training, validation and test files of the three released classifiers, plus the files of the other
training runs for reference. Collected on 2026-12-22 from the author's exports of the GPU server
(`~/Downloads/thesis thesis data data/` and `~/Downloads/finetune_datasets_update_2026-12-22/`).

- Training scripts and hyperparameters: `models_finetune/bertencoderclassifiers/`.
- Base model of every run: `dicta-il/neodictabert`.
- The CSV and JSON files are not tracked by git (several are larger than GitHub's 100 MB limit; see `.gitignore`).
  This README and the small text files are tracked.
- Labels: `entailment` = faithful, `contradiction` = unfaithful. `error_types` is a comma-separated list of the
  20 injected error families.

## Which folder belongs to which released model

| Folder | Released model (Hugging Face name) | Task | Input |
|---|---|---|---|
| `1_binary_verifier_RELEASED_041225/` | `NLI-hebrew-binary-correctness-metric` | Is the summary faithful? This is the MorphEvalHeb score. | article + full summary, 4,096 tokens |
| `2_article_level_detector_RELEASED_041225/` | `hebrew-multilabel-correctness-error-detection` | Which error families does the claim contain? | article + one summary claim, 3,072 tokens |
| `3_claim_to_claim_detector_RELEASED_021225/` | `hebrew-multilabel-correctness-error-detection-evidence-to-claim` | Which family turned the original claim into the corrupted one? | original claim + corrupted claim, 512 tokens |
| `other_runs/` | none of the released models | Earlier or later training runs | |

How each match was established: every released model ships its own record of the files it was trained on
(`training_info.txt` or `script_arguments.json` under `paper/results/hf/<model>/`, copied into each folder here).

---

## 1_binary_verifier_RELEASED_041225

Training run of 4 Dec 2025: 1 epoch, effective batch size 16, learning rate 2e-5, best checkpoint by validation F1.

| File | Rows | Faithful / unfaithful | Server path | Verified |
|---|---|---|---|---|
| `train.csv` | 18,238 | 8,454 / 9,784 | `/home/avramit/classifier/04122025/datasets/classifier/mergearticlesummarylevel/train.csv` | MD5 `043ce33d…` identical to the server copy |
| `validation.csv` | 2,239 | 926 / 1,313 | `/home/avramit/classifier/01122025/datasets/classifiers/validation.csv` | Row count equals the run's `eval_samples` |
| `test.csv` | 2,918 | 1,218 / 1,700 | `/home/avramit/classifier/01122025/datasets/classifiers/test.csv` | Its pairs equal the released `predictions.csv` |

- `train_combination_summary.txt`: how the training file was built. 2,736 rows from `bk_pr_combined.csv`
  (back-translations and paraphrases), 5,502 from `mafa_combined.csv` (MAFAT references and injected negatives),
  10,000 sampled from the Hebrew mFACT training set.
- `build_info_validation.txt`, `build_info_test.txt`: the same for validation and test.
- `training_info.txt`, `all_results.json`: the run's own record (train 18,238; test accuracy 0.9664, F1 0.9602).
- Columns used in training: `premise` (article), `hypothesis` (summary), `label`.

**Relation to the 4,024-pair benchmark** (`thesisdatasets/train_datasets/Correctness/data/benchmark/combined.csv`),
from `paper/results/eval/check_leakage_released_runs.txt`:

- 2,818 benchmark pairs are in `test.csv`. The other 1,206 are unsampled rows of the same source files.
- No benchmark pair is in `train.csv` or `validation.csv`.
- No Natural article is in `train.csv`. Six of the 303 Injected articles are, with other summaries (34 benchmark
  rows); the Injected AUC without them is 0.9950 (all rows: 0.9952).
- `train.csv` and `test.csv` share no pair; 3 of the 1,352 test articles also occur in training (28 test rows).

## 2_article_level_detector_RELEASED_041225

Claim-level multi-label run of 4 Dec 2025 ("Setup 2, v2"): 2 epochs, effective batch size 32, cosine schedule.

| File | Rows | Documents | Server path | Verified |
|---|---|---|---|---|
| `train_cleaned.csv` | 43,326 | 615 | `/home/avramit/classifier/04122025/datasets/classifier/articleclaimlevel/train_cleaned.csv` | MD5 `04442bc9…` identical to the server copy |
| `mafat_validation.csv` | 8,502 | 138 | `/home/avramit/classifier/01122025/datasets/classifiers/claimlevel/mafat_validation.csv` | Path named in `script_arguments.json` |
| `mafat_test.csv` | 20,825 | 328 | `/home/avramit/classifier/01122025/datasets/classifiers/claimlevel/mafat_test.csv` | Path named in `script_arguments.json` |

- Columns: `premise` (full article), `hypothesis` (one corrupted claim), `error_types`, `label`, `doc_id`,
  `original_claim`.
- **Every row is a corrupted claim.** The detector never saw a faithful claim, so it predicts at least one family
  for faithful text too; apply it only to summaries the verifier has flagged.
- `mafat_test.csv` contains all 138 validation documents (8,612 of its rows) and many repeated pairs. The run did
  not evaluate during training, so validation was not used for model selection.
- Training documents shared with validation or test: 1.
- Relation to the benchmark: 1 of the 303 Injected articles (2 benchmark rows) is among the training documents;
  193 are among the test documents.

## 3_claim_to_claim_detector_RELEASED_021225

Claim-pair multi-label run of 2 Dec 2025 ("Setup 3"): 1 epoch, effective batch size 32, cosine schedule.

| File | Rows | Faithful / unfaithful | What it is | Verified |
|---|---|---|---|---|
| `train.csv` | 40,096 | 20,048 / 20,048 | Pairs regenerated from `source_json/train.json` with the project's parser | **Not verified** against the server file `…/mafat_json/parse_orgclaim_augclaim/train.csv` |
| `val.csv` | 7,676 | 3,838 / 3,838 | Same, from `source_json/val.json` | Not verified |
| `test_pairs_with_labels.csv` | 41,650 | 20,825 / 20,825 | The pairs the released predictions were made on, with their family labels | Reproduces the reported micro P/R/F1 0.674 / 0.945 / 0.787 |
| `source_json/{train,val,test}.json` | 346 / 59 / 112 articles | | Augmentation output the CSVs were built from | |

- Columns: `premise` (original claim), `hypothesis` (corrupted claim, or the original claim again for a faithful
  row), `error_types`, `label`.
- `test_pairs_with_labels.csv` was built on 2026-12-22 from `2_…/mafat_test.csv`: each corrupted claim paired with
  its `original_claim`, plus one identity pair per row. The released `predictions.csv` has an empty label column;
  this file supplies the labels (`paper/results/setup3_per_family.py`). 42 of the 41,650 prediction rows have no match.
- The regenerated 12,192-row test file from the first export is **not** the file the model was tested on and is
  not copied here.
- Per-family scores and the check on unique pairs: `paper/results/setup3_per_family.csv`,
  `paper/results/setup3_per_family_checks.txt`.

---

## other_runs (not the released models)

| Folder | Run | Files | Note |
|---|---|---|---|
| `binary_011225_8081/` | Binary verifier, 1–2 Dec 2025, 4 epochs | `train.csv` (8,081 rows), `run_output/` | Its validation and test files are the ones in folder 1. Source of the "96.78% accuracy / 96.20% F1" figure in older documents (validation numbers of this run). No benchmark pair in its training file. |
| `binary_171225_24168/` | Binary verifier, 17 Dec 2025, 2 epochs; also the data of the summary-level multi-label run ("Setup 1") | `train.csv` (24,168), `validation.csv` (3,904), `test.csv` (4,836), both runs' `training_args` | Matched by date and row counts, not by checksum. Validation and test share 433 pairs. In the multi-label run, 6,500 training rows from mFACT are unfaithful but carry no `error_types`. |
| `article_level_detector_v1_021225/` | Claim-level detector, first run of 2 Dec 2025 | `mafat_train.csv` (32,755 rows, 459 documents), `training_args_v1.txt` | Replaced by the 4 Dec run in folder 2, which used the same validation and test files. |

Not copied: `augmentation_claim_level (2).csv` (the raw upload with the same 43,326 rows as `train_cleaned.csv`) and
the early Hebrew mFACT binary run (its files were not in the exports).

## Checks that use this folder

| Script | Output | Question |
|---|---|---|
| `paper/results/eval/check_leakage_released_runs.py` | `check_leakage_released_runs.txt`, `check_leakage_released_rows.csv` | Are benchmark pairs or articles in the released models' training files? |
| `paper/results/eval/check_leakage.py` | `check_leakage.txt` | The same for the two other binary runs |
| `paper/results/eval/check_benchmark_split.py` | `check_benchmark_split.txt` | Which benchmark pairs are in the verifier's test split |
| `paper/results/setup3_per_family.py`, `setup3_per_family_checks.py` | `setup3_per_family.csv`, `setup3_per_family_checks.txt` | Per-family scores of the claim-to-claim detector |

The first two scripts take the export folders in `~/Downloads/` as arguments; the layout there differs from this
folder's.
