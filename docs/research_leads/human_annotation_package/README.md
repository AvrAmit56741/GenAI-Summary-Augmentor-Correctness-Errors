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
- The verifier score is stored for the flagged groups only; score the unflagged items before computing its AUC.
- Effort: median article about 1,100 words and median summary about 460 words; expect roughly 15 minutes per item,
  about 50 hours per annotator. Run the first 30 items as a pilot and check agreement before continuing.

## Procedure

1. Give each annotator `guidelines_he.md` and one sheet. They work independently.
2. Pilot: first 30 items. Run `compute_agreement.py`. If kappa is below about 0.6, discuss the disagreements, refine
   the guidelines, and discard the pilot items from the final numbers.
3. Full run, then `compute_agreement.py` again; disagreements are resolved by a third reader or reported as is.
