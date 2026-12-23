# Human check of the 88 real error/correction pairs

Purpose: the 88 pairs (a real LLM error and its minimal correction) carry the paper's paired test on real errors and
are the training data of server experiment 9. Their corrections were written and verified by LLMs. Here two native
Hebrew speakers judge them blind. The result gives: how many recorded errors a human confirms, how many corrections
a human accepts, agreement between the two, and whether a human calls the difference grammatical or a swapped detail.

| File | For whom | Content |
|---|---|---|
| `guidelines_he.md` | Annotators | Task, questions, rules, one worked example (Hebrew) |
| Web page `summary_augmentation/pages/5_📝_Human_Annotation_Real_Error_Pairs.py` | Annotators | The same task in the Streamlit app |
| `sheet_annotator_A.csv`, `sheet_annotator_B.csv` | Annotators | The same items for work in a spreadsheet instead of the page |
| `items.csv` | Researchers; read by the page | 88 items: article, suggested passage, summary text before the sentence, sentence 1, sentence 2 |
| `key_DO_NOT_SHARE.csv` | Researchers only | Which sentence is the LLM's, model, recorded family, the edit, fold of experiment 9 |
| `build_package.py` | Researchers | Rebuilds the files (seed 0) |
| `compute_agreement.py` | Researchers | Agreement and results once both have finished |

## What the annotator sees and answers

Article (with an automatically suggested passage), the summary text before the sentence, and the two versions of the
sentence in random order with the differing words highlighted. Not shown: which version the LLM wrote, the model, the
recorded error family, the LLM's reasoning.

| Question | Answer codes in the file |
|---|---|
| Is sentence 1 supported by the article? | `supported`, `not_supported`, `cannot_tell` |
| Is sentence 2 supported by the article? | the same |
| Do the two sentences differ in meaning? | `yes`, `no` |
| Kind of difference | `grammatical`, `detail_swap`, `other` |
| Confidence | `1`, `2`, `3` |
| Comment (optional) | free text |

Effort: median article about 1,100 words, sentences about 10 words; about one to two minutes per item with the
suggested passage, so one and a half to three hours per annotator.

## The web page

```bash
pip install streamlit pandas
streamlit run "summary_augmentation/pages/5_📝_Human_Annotation_Real_Error_Pairs.py"     # this page alone
streamlit run summary_augmentation/ui.py                                                  # the whole app; the page is in the sidebar
```

- The annotator signs in with a code you give them (for example `A` and `B`). Answers are saved after every move to
  `answers/answers_<code>.csv`; the same code resumes at the first unfinished item.
- The sidebar has a download button for the answers file and an upload box to continue from a downloaded file (needed
  on hosts that do not keep files between restarts).
- `ANNOTATION_ACCESS_CODE` (environment variable or Streamlit secret): when set, the page asks for it at sign-in.
- `ANNOTATION_ANSWERS_DIR`: another folder for the answer files.

Before exposing it:

- Expose this page alone, with the first command above. The whole app has pages that call paid APIs and show other data.
- Set `ANNOTATION_ACCESS_CODE`.
- The page reads only `items.csv` and `guidelines_he.md`. A host that serves the repository's files as static files
  would also serve `key_DO_NOT_SHARE.csv`; Streamlit does not, but do not put the folder behind a plain file server.
- The articles are published news texts; e-mail addresses and phone numbers in them are replaced by `[email]` and `[phone]`.

## After both have finished

```bash
python compute_agreement.py            # reads the two files in ./answers
```

Writes `agreement_results.txt` and `validated_pairs.csv`. Reported: Cohen's kappa on the 176 sentence judgments, the
share of LLM sentences judged not supported, the share of corrections judged supported, pairs valid by both
annotators, the share of differences judged grammatical by both, per model and per recorded family, and the items
with a disagreement.

## Protocol, fixed before annotation (23 Dec 2026)

| Item | Fixed choice |
|---|---|
| A pair is valid | both annotators: the LLM's sentence `not_supported` and the correction `supported` |
| Main agreement figure | Cohen's kappa over the 176 sentence judgments (three categories) |
| Disagreements | reported as they are; no third reader is planned |
| Use in the paper | the paired test on real errors and experiment 9 are reported on all 88 pairs and on the pairs valid by both |
| Pilot | the first 15 items; if kappa is below about 0.6, discuss the guidelines, then restart with those items excluded |

## Limits

- Every item was first found by an LLM judge, so the set holds errors that judges can see.
- The annotators judge one sentence in context, not the whole summary.
- The suggested passage was chosen by an LLM; it is found word for word in the article in 52 of 88 items. It can
  steer the annotator, which is why the full article is always shown.
