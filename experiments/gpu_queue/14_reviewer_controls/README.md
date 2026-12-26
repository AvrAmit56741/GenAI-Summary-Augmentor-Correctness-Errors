# Experiment 14: reviewer controls for the sentence verifier

Controls that reviewers asked for and that need no human annotators. The folder reuses the data, the
training script and the arms of experiment 13 (`../13_source_dependent_sentence_verifier`); it adds
test files, two CPU checks, new arm names and one results table.

## What each part answers

| Part | Reviewer doubt | What is run | Where |
|---|---|---|---|
| A. Source-free check | "The corrections are LLM-written; a model may detect their style, not the error" | A classifier trained on the 179 real pairs WITHOUT the article (five folds by article) | CPU |
| B. Edit-status check | "Four-row items can be solved by detecting which inputs were edited" | Two detectors that each see one input only (edited evidence? injected sentence?), combined into a match score | CPU |
| C. Identical input | "The two versions of a real pair get different evidence; baselines get other input" | All 179 pairs with ONE evidence passage for both versions, retrieved with the words the versions share; every model scored on it | GPU |
| D. Structured test | "The control tests use the same templates as the control training items" | 200 items generated from structured facts; the claim states the fact with the converse relation (A beat B / B lost to A), which no training item does | GPU |
| E. Edited evidence on real errors | "Sample is small; lexical baselines are missing" | The test now holds the newer real pairs too (32 items at six sentences: 20 first, 12 newer); baselines are scored on it | GPU |
| F. Same writing style | Same doubt as A, tested on the verifier itself | Qwen3 8B rewrites BOTH versions of every pair with one prompt; the verifier is scored on the rewritten pairs | GPU |
| G. Reworded edited evidence | "The verdict may follow copied words" | Part E with both passages rewritten in other words by Qwen3 8B | GPU |
| H. Control kinds left out | "Robustness may be specific to trained constructions" | Ten arms, each trained without one kind of control item, tested on that kind | GPU |
| J. Evidence conditions | "Separate retrieval from verification" | All 179 pairs with one shared passage: evidence of the erroneous sentence, of the corrected one, their union, forced (the article sentences holding the corrected words), unrelated, none | GPU |
| K. Larger edited-evidence test | "Only 20 real errors" | 37 items with exact replacement (32 retrieved + 5 forced), plus items where Qwen3 8B edits the evidence for the remaining pairs (to be read before use) | GPU |
| L. Factorial | "Which ingredient moves which ability" | 2x2x2: Hebrew-specific errors x counterfactual rows x control items, same start, same budget (8 arms) | GPU |
| M. Within-pair analysis | "Pooled AUC does not use the paired design" | Score change of each pair when its error is corrected, with paired article bootstrap | CPU |
| I. Families left out | "Does a Hebrew-specific family carry over to an unseen one?" | Seven arms, each trained without one Hebrew-specific family (three were run before; four are new) | GPU |

## Results already obtained locally (26 Dec, CPU, six evidence sentences)

**A. Source-free check.** No article, 179 pairs, 114 articles:

| Classifier | AUC | Corrected above erroneous |
|---|---|---|
| Character n-grams (2-5) | 0.481 [0.46, 0.50] | 52% |
| Word n-grams (1-2) | 0.486 [0.47, 0.51] | 44% |

The corrected and the erroneous sentences cannot be told apart from their wording. On the server the
same script runs a third classifier on frozen encoder embeddings (`ENCODER=<hub id>`).

**B. Edit-status check.** 1,406 training items, 129 held-out items:

| Detector | Edited evidence, AUC | Injected sentence, AUC | Match score: two-sources AUC | Verdict reverses |
|---|---|---|---|---|
| Character n-grams | 0.52 | 0.55 | 0.516 | 7% |
| Word n-grams | 0.53 | 0.51 | 0.531 | 5% |

Neither input reveals whether it was edited, so the match of edit status does not give the label
(MorphEvalHeb-Sent: 0.90 and 84% on the same items).

**M. Within-pair analysis** (179 pairs, returned server runs, six sentences; D = score of the corrected minus the erroneous version):

| System | D>0 | D>0.05 | D>0.10 | mean D | D<-0.05 | AUC |
|---|---|---|---|---|---|---|
| Sent (main) | 66% | 29% | 26% | 0.170 | 6% | 0.626 |
| Two-row | 68% | 23% | 21% | 0.159 | 5% | 0.631 |
| Four-row, no control items | 69% | 28% | 27% | 0.166 | 8% | 0.634 |
| Doc, sentence input (three sentences) | 63% | 20% | 18% | 0.066 | 8% | 0.536 |
| HebNLI (three sentences) | 59% | 26% | 20% | 0.044 | 16% | 0.542 |

Sent minus Doc: D>0 +3 points [-4, +11] (not significant); mean D +0.10 [0.05, 0.16]; D>0.10 +9 points [2, 15].
Sent minus HebNLI: D>0 +6 [-3, +15]; mean D +0.13 [0.07, 0.18]; D<-0.05 -9 points [-15, -4].
Sent minus two-row: D>0.05 +6 points [2, 10]; AUC -0.005 [-0.02, 0.01].
By a rule that uses no model output (corrected words verbatim in the retrieved evidence, 54 pairs): Sent AUC 0.70
on these and 0.59 on the other 125; HebNLI 0.56 and 0.53. The GPT models are not in this table: their per-pair scores
are no longer on disk.

**Reference numbers for the new tests** (untrained HebNLI, six sentences, scored locally):
structured test AUC 0.76 (converse 0.69, embedded 0.66, lexical conflict 0.87, combined 0.86);
shared-evidence real pairs AUC 0.53. Word overlap cannot exceed 0.50 on the structured test by
construction (checked in `validate_data.py`).

## How to run on the GPU server

```bash
cd experiments/gpu_queue/14_reviewer_controls
export PYTHON=<python of the environment>
export CLEAN=<folder of verifier_CJ_seed42>      # the clean-data checkpoint, as in experiment 13
export K=6                                       # evidence sentences of the main model (default)

./run.sh prepare        # builds the data of experiment 13 and the tests of this folder; must end with
                        # "24 of 24 checks passed" (experiment 13) and "14 of 14 checks passed"
./run.sh cpu            # parts A and B again, with ENCODER=dicta-il/neodictabert for the third classifier
./run.sh rewrites       # parts F, G, K: Qwen3 8B writes the rewritten files (about 560 short generations)
./run.sh identical      # parts C, D, E, F, G: baselines, Qwen3 8B zero-shot, and 9 training runs
                        #   (clean_cj, clean_two_row, clean_robust x seeds 42 13 7)
./run.sh factorial      # part L: 24 training runs (8 arms x 3 seeds)
./run.sh within         # part M on the runs of this folder -> results/WITHIN_PAIR_k6.md
./run.sh controls       # part H: 30 training runs (10 kinds x 3 seeds)
./run.sh families       # part I: 27 training runs (7 families + 2 reference arms, x 3 seeds)
./run.sh aggregate      # tables -> results/RESULTS_k6.md
```

Order by value if GPU time is short: `prepare`, `cpu`, `rewrites`, `identical`, then
`within`, `factorial`,
`SEEDS=42 ./run.sh controls`, then the remaining seeds, then `families`.

A kept model needs no training: `./run.sh score main_seed42 <model folder>` scores it on every test
of the data folder (the main model was kept by Block 5 of experiment 13).

Each run is skipped if its folder holds a `done` file; a failed run does not stop the queue. Run
`rewrites` before `identical`, because the runs score only the test files present when they finish.
Copy back `results/` and the `outputs_k6/*/` folders without the `model` subfolders.

## Files

| File | Role |
|---|---|
| `build_real_shared_test.py` | Part C: writes `xreal_shared.csv` |
| `build_structured_ood_test.py` | Part D: writes `xtest_structured_ood.csv`; asserts that its names and verbs are absent from the control training items and that word overlap never favours the supported sentence |
| `make_qwen_rewrites.py` | Parts F, G, K: writes `xtest_real_edited_llm.csv`, `edited_evidence_sample_to_read.csv`, `xreal_symmetric.csv`, `xreal_symmetric_kept.csv`, `xtest_real_edited_reworded.csv`, `rewrites_sample_to_read.csv`; `LIMIT=n` for a smoke run |
| `build_real_conditions.py` | Parts J and K: writes six `xreal_<condition>.csv` files and `xtest_real_edited_forced.csv` |
| `within_pair.py` | Part M |
| `source_free_artifact.py`, `edit_status_baseline.py` | Parts A and B |
| `validate_data.py` | 14 checks of the test files |
| `aggregate.py` | Tables 1-6 from the run folders |
| `run.sh` | Entry point |

Changes in experiment 13 that this folder relies on: `train.py` and `gpu_server/baselines_same_evidence.py`
score every `xtest_*.csv` (four-row format) and `xreal_*.csv` (real-pair format) in the data folder;
`build_same_words_train.py` writes ten `evq_train_robust_wo_<kind>.csv` files; `gpu_server/run.sh` has
the arms `clean_robust_wo_<kind>` and `clean_without_{pronoun,construct,direction,connective}`;
`build_real_four_row_test.py` reads both real-pair sets; `train.py` takes `ADD_CONTROLS=1` and `gpu_server/run.sh` has the factorial arms `fx_{g,h}{2,4}{n,c}`
(g = generic errors only, h = generic + Hebrew-specific; 2 or 4 rows; c = with control items). `FX_INIT=<checkpoint>` starts the factorial from another checkpoint.

## How to read the results

| Table | Supports the paper if | Otherwise |
|---|---|---|
| 1. Shared evidence | The AUC of the main model stays within 0.03 of its AUC with separate evidence (0.63), and above HebNLI | The gain came partly from the evidence each version retrieved; report the shared-evidence number |
| 1b. Same writing style | The AUC on the pairs whose difference was kept stays near the original | Part of the signal is the writing style of the corrections |
| 2. Structured test | Main model clearly above HebNLI (0.76) and the two-row arm, on `converse` and `lexical_conflict` | The control result is specific to the trained constructions; state the scope |
| 3. Edited evidence, real errors | Four-row above two-row on the 32 items, in both sources | The earlier +25 points was a small-sample result |
| 3b. Reworded evidence | The verdict still reverses when the decisive words are no longer verbatim | The verdict follows copied words |
| 1c. Evidence conditions | `unrelated` and `none` fall to about 0.5; `forced` and `union` above `shared` means retrieval is the bottleneck | No gain from better evidence: the remaining difficulty is verification |
| 3c. Correct evidence reversal | Four-row above two-row on the 37 exact items and on the LLM-edited items, also with the 0.05 margin | The effect is limited to verbatim replacement |
| 7. Factorial | Hebrew-specific errors move the real pairs; counterfactual rows move the two-sources test; control items move the word-matching tests; each leaves the others about unchanged | The three ingredients are not separable |
| 4. Control kinds left out | AUC on a left-out kind stays far above the arm with no control items (0.52 / 0.66) | Robustness is learned per construction |
| 5. Families left out | Left-out family is flagged far above the generic-only arm | Hebrew-specific supervision does not carry over between families |

Read `rewrites_sample_to_read.csv` before using tables 1b and 3b: an LLM may change a fact while rewording.
All parts are reported together, whatever their outcome.

## Validation done before the run (local, 26 Dec)

- Experiment 13 data checks on the rebuilt six-sentence data: 24 of 24 passed.
- `validate_data.py` of this folder: 14 of 14 passed.
- `baselines_same_evidence.py` ran end to end on the new tests with HebNLI (numbers above).
- `train.py` in scoring-only mode (`EVAL_ONLY=1`) ran on the new tests with the same model, as a test of the new code path.
- `make_qwen_rewrites.py` ran end to end with a small open model on six pairs and three edited-evidence items (`LIMIT=3`).
- A factorial arm (Hebrew-specific errors, four rows, control items) ran for four steps and scored every new test file.
- `make_qwen_rewrites.py`, including the LLM evidence edit, ran with a small open model on a few items.
- Not tested locally: the training arms `clean_robust_wo_*` and the four new `clean_without_*` arms
  (they differ from tested arms only by the training file or the family list), and Qwen3 8B itself.

## Not in this folder

- A frozen prospective test set and other correction writers need new LLM calls through a paid API.
- An external human-annotated Hebrew benchmark was not located and checked.
- GPT-5.4 on identical input needs API credit; its script reads `xreal_shared.csv` directly.
