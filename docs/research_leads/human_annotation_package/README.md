# Human annotation package: faithfulness of real LLM summaries (gap A1)

Purpose: the paper has no human judgments of real LLM-generated Hebrew summaries. Two native Hebrew speakers judge
198 summaries blind; the result gives (1) the precision of the LLM judges that found the errors, (2) what the judges
missed, (3) a human-labelled test set for the verifier, and (4) inter-annotator agreement.

| File | For whom | Content |
|---|---|---|
| `guidelines_he.md` | Annotators | Task, rules, error types A–H with Hebrew examples, how to fill the sheet |
| `sheet_annotator_A.csv`, `sheet_annotator_B.csv` | Annotators (one each) | 198 rows: item id, article, summary, empty answer columns. UTF-8 with BOM; opens in Excel and Google Sheets |
| `items.csv` | Researchers | The same items without answer columns |
| `key_DO_NOT_SHARE.csv` | Researchers only | Per item: sample group, model, catalog finding ids, the verifier's stored P(faithful) |
| `build_package.py` | Researchers | Rebuilds the sample (seed 0) |
| `compute_agreement.py` | Researchers | Cohen's kappa and the result tables, once sheets are filled |

## Sample (198 summaries, random order)

| Group | n | What it is |
|---|---|---|
| `newer_flagged` | 66 | Every stored summary of the ten newer models in which the LLM judges confirmed an error |
| `older_flagged` | 60 | Random draw from the 265 summaries of the five older models with LLM-found errors |
| `newer_unflagged` | 72 | Summaries from the same generation runs with no catalog finding, about 5 per model |

Annotators do not see the group, the model, or what the judges found.

## Known limits

- No unflagged summaries of the five older models are included (their full generation pools are not stored with
  articles in one place), so "what the judges missed" is measured on the newer models only.
- The unflagged group includes Amazon Nova Lite, which is not one of the 15 models of the paper.
- Flagged summaries are over-represented (126 of 198), so the sample's unfaithful rate is not a prevalence estimate.
- The verifier score is stored for all 198 items (the 72 unflagged ones were scored on 23 Dec with
  `score_unflagged.py`). Its distribution is nearly the same in the three groups (median 0.9985 in each).
- Effort: median article about 1,100 words and median summary about 460 words; expect roughly 15 minutes per item,
  about 50 hours per annotator. Run the first 30 items as a pilot and check agreement before continuing.

## Procedure

1. Give each annotator `guidelines_he.md` and one sheet. They work independently.
2. Pilot: first 30 items. Run `compute_agreement.py`. If kappa is below about 0.6, discuss the disagreements, refine
   the guidelines, and discard the pilot items from the final numbers.
3. Full run, then `compute_agreement.py` again; disagreements are resolved by a third reader or reported as is.

## Evaluation protocol, fixed before annotation starts (22 Dec 2026)

Written down now so that no choice below can be made after seeing the human labels.

| Item | Fixed choice |
|---|---|
| Gold label | A summary is unfaithful if both annotators mark it unfaithful, or if the third reader does after a disagreement. Results are also reported on the items where the two annotators agree. |
| Pilot | The first 30 items are a pilot. If the guidelines change after it, those 30 are excluded from all final numbers. |
| Verifier | The released checkpoint of 4 Dec 2025 (`NLI-hebrew-binary-correctness-metric`), input and truncation as in `paper/results/eval/exp_real_errors_all_models.py`. No retraining or tuning on these items. |
| Retrained verifiers | Any model from `experiments/verifier_retrain_sparse_errors/` is scored as a separate row and named as trained after the released one. Its checkpoint is chosen on `validation_sparse.csv` only. |
| Thresholds | Two, both fixed in advance: P(faithful) < 0.5, and P(faithful) < 0.9945 (the 5% false-alarm point on benchmark references, from `single_edit_baselines_summary.csv`). |
| Baselines | Jev, FineSurE, G-Eval and the zero-shot judge, with the prompts, models and settings used for the benchmark table. No prompt changes. |
| Statistics | ROC AUC with article-grouped bootstrap intervals; balanced accuracy and recall on unfaithful summaries at the two thresholds; Cohen's kappa between annotators. |
| Reported regardless of outcome | All of the above for every method, including the released verifier if it scores at chance. |
| LLM judges that built the catalog | Precision = share of `*_flagged` summaries that the annotators mark unfaithful; missed errors = share of `newer_unflagged` summaries they mark unfaithful. |
