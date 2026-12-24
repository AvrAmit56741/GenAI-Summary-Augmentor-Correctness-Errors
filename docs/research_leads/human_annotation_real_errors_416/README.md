# Human annotation of the screened real errors (built 24 Dec 2026)

Purpose: the human decision the paper lacks. For each sentence of a real LLM summary: is there a factual error against the article,
and of which declared family. The sentences that both annotators mark as a factual error of a declared family are the test set on
which the metric is judged.

| | |
|---|---|
| Items | 395 sentences that hold a screened recorded error (415 of the 416 errors; some sentences hold two). Control sentences with no recorded error are left out for now (the author's decision, 24 Dec); `CONTROLS=99 python build_package.py` adds them |
| Order | first 178 items = the top-priority error sentences (three LLM judges confirmed them, or the sentence verifier flags them); then the other 217 |
| Blind | without controls every item is a recorded error and an annotator who knows this may lean toward "error"; state it in the paper. Nothing on screen says which LLM wrote it, which family was recorded, or what any model scored |
| Questions | 1 factual error / no error / language slip only / cannot tell; 2 family (26 options and "other"), only for a factual error; 3 the wrong words (optional); 4 confidence; 5 comment |
| Page | `summary_augmentation/pages/6_📝_Human_Annotation_Real_Errors_Screened.py`; answers in `answers/answers_<code>.csv` |
| Time | about 1 minute per item; the first 178 items about 3 hours |

Rules fixed before annotation:
- Two annotators work alone. The second annotator works with the AI buttons hidden (`ANNOTATION_AI_HINT=0`).
- An item counts as a confirmed in-scope error when both annotators answer "factual error" and both choose a declared family (not "other"). Disagreements go to a third reader.
- Report Cohen's kappa for question 1 (factual error against the rest) and for the family, and how many answers were filled from an AI suggestion (`ai_suggestion_accepted`).
- If control sentences are added later, they give the share of sentences without a recorded error that humans still find wrong.

Files: `build_package.py` (seed 0), `items.csv`, `articles.csv`, `guidelines_he.md`, `key_DO_NOT_SHARE.csv` (kind, finding ids, LLM, family label, tier, judge votes, verifier flag; never shown to annotators, never read by the page).
Source of the list: `experiments/gpu_queue/13_source_dependent_sentence_verifier/real_test_subsets/filtered.csv`.
