# Experiment 13: local results on the Mac (24 Dec 2026, evening)

Runs and analyses made on the Mac (MPS) while the GPU queue was running. Every training run here is **one seed**; the
server queue repeats them with three seeds (`../../gpu_server/README.md`). Files hold scores only: no weights, no article text.

## 1. Four-row training from a Hebrew NLI model (`nli_start`, seed 42)

Start: `ronke21/hebnli-neodictabert` (NeoDictaBERT fine-tuned for NLI; entailment class read as "supported"). It never saw
the benchmark, the injected data or the articles of the real errors. Same recipe as `four_row`: 3,000 steps, learning rate
1e-5, margin 2. Files: `nli_start_seed42/`.

| Step | Two sources, all (123) | Hebrew-specific edits (38) | All four rows right | Real pairs AUC | Erroneous / corrected flagged |
|---|---|---|---|---|---|
| 0 | 0.63 | 0.56 | 12% | 0.53 | 54 / 49 |
| 500 | 0.83 | 0.72 | 37% | 0.59 | 30 / 21 |
| 1,000 | 0.88 | 0.79 | 50% | 0.63 | 45 / 27 |
| 1,500 | 0.89 | 0.83 | 45% | 0.63 | 38 / 20 |
| 2,000 | 0.90 | 0.84 | 57% | 0.65 | 57 / 38 |
| 2,500 | 0.91 | 0.86 | 60% | 0.64 | 45 / 26 |
| 3,000 | 0.91 | 0.86 | 59% | 0.64 | 45 / 28 |

At the last step: one wrong word AUC 0.84 (69% of the edited and 20% of the faithful sentences flagged); real pairs ranked
by a margin of 0.05: 30%; same evidence for both versions 0.64; evidence alone 0.53; role swap 0.99 (below).
For comparison, `four_row` from the released verifier on the server (three seeds): two sources 0.89-0.92, Hebrew-specific
0.85-0.89, all four right 54%, real pairs 0.61, one wrong word 0.82.

The step-to-step movement of the flag rates (30 / 21 to 57 / 38) shows that the 0.5 threshold is not stable during
training; the AUC is. One seed: the 0.64 on 92 pairs is inside the noise of the other arms until the server seeds are in.

## 2. Role-swap test (48 hand-written items, `../../build_role_swap_test.py`)

Both passages hold the same words and only who-did-what differs. Files: `role_swap/`.

| Model | Two-sources AUC | Preference reverses | agent / patient | direction | gender pronoun | negation | number | tense |
|---|---|---|---|---|---|---|---|---|
| Released verifier, sentence input | 0.42 | 2% | 0% | 0% | 12% | 0% | 0% | 0% |
| four_row seed 42 | 0.65 | 42% | 0% | 88% | 0% | 100% | 62% | 0% |
| four_row seed 13 | 0.68 | 58% | 38% | 100% | 0% | 100% | 88% | 25% |
| four_row seed 7 | 0.71 | 60% | 75% | 62% | 0% | 100% | 100% | 25% |
| HEntailment (no training) | 0.51 | 35% | 50% | 88% | 12% | 0% | 12% | 50% |
| HebNLI (no training) | 0.99 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| **nli_start seed 42** (HebNLI + four-row training) | 0.99 | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

Per-kind columns: share of items whose preference reverses with the evidence. The four-row models from the released
verifier solve the kinds in which the sentence is nearly a phrase of the passage and fail gender pronouns; HebNLI solves
the test as it is, and four-row training keeps that. The items are short and templated, the style of NLI data.

## 3. Retrieval on the real pairs (`../../gpu_server/retrieval_variants.py`, BGE-M3)

Three four-row models of the Mac (seeds 42, 13, 7) and the start checkpoint. Erroneous / corrected flagged, AUC, share of
pairs ranked correctly. Files: `retrieval/`.

| Retrieval | Corrected word in the evidence | seed 42 | seed 13 | seed 7 | Start checkpoint |
|---|---|---|---|---|---|
| character TF-IDF (the paper's) | 58% | 43 / 28, 0.61, 65% | 47 / 25, 0.61, 65% | 50 / 37, 0.59, 62% | 47 / 41, 0.53, 58% |
| dense | 55% | 47 / 28, 0.63, 66% | 39 / 24, 0.63, 66% | 46 / 30, 0.62, 67% | 50 / 41, 0.54, 61% |
| hybrid (sum of ranks) | 57% | 43 / 27, 0.62, 64% | 42 / 24, 0.62, 64% | 45 / 29, 0.62, 63% | 42 / 36, 0.54, 70% |
| oracle | 72% | 45 / 26, 0.62, 73% | 42 / 24, 0.63, 75% | 48 / 34, 0.63, 73% | 46 / 39, 0.54, 76% |

Oracle: both versions read the evidence of the corrected sentence, with one sentence swapped in so that it holds a corrected
word whenever the article has one (72% is every pair whose article holds one). Better retrieval adds about 0.02 AUC.

## 4. Does the model read the evidence? (real pairs, three four-row models)

| Evidence | Erroneous / corrected flagged | AUC |
|---|---|---|
| Own retrieved evidence | 43-50 / 25-37 | 0.59-0.61 |
| None ("-") | 98-99 / 97-99 | 0.52-0.56 |
| Evidence of a pair from another article | 99-100 / 100 | 0.53 |

## 5. Two sources on real errors (`../../build_real_four_row_test.py`)

The evidence of a real pair edited to state the erroneous sentence. Only 15 of the 92 pairs qualify (the corrected span
must stand in the evidence), so this is an indication only. Files: `real_four_row/`.

| Model | Two-sources AUC | Preference reverses |
|---|---|---|
| Released verifier, sentence input | 0.59 | 47% |
| four_row seeds 42 / 13 / 7 | 0.69 / 0.67 / 0.66 | 67 / 87 / 60% |

## 6. Why two_row and Qwen3-8B "rank" more real pairs correctly (analysis of existing score files)

From the server runs in `../../gpu_server/results/server_24dec/runs/` and the zero-shot Qwen3-8B scores of the Mac.

| Model | Ranked correctly (any difference) | By a margin of 0.05 | Wrongly by 0.05 | Pairs whose scores differ by less than 0.02 |
|---|---|---|---|---|
| Released verifier, sentence input | 58% | 18% | | |
| two_row (3 seeds) | 72% | 26% | 7% | 62% |
| four_row (3 seeds) | 64% | 30% | 10% | 55% |
| clean_cj (3 seeds) | 67% | 29% | | |
| Qwen3-8B, zero-shot | 80% | 29% | 3% | 61% |

The differences in "ranked correctly" come from near-ties. With a margin of 0.05 the models are level (26-30%).
Article-bootstrap intervals (three seeds per arm, articles resampled): real-pair AUC four_row minus two_row 0.00
[-0.03, 0.02]; clean_cj minus four_row +0.01 [-0.01, 0.04]; fam_hebrew minus fam_generic +0.05 [0.01, 0.11]; fam_both minus
fam_generic +0.06 [0.03, 0.10].

## 7. Real pairs by kind of error (`SCOPE.md`, from `../../gpu_server/scope_and_ensemble.py`)

The kinds are one reading of the 88 errors (`../real_pair_reading.json`), made before these runs and without model scores;
nobody else has checked it, so this locates the signal and is not a test set. AUC, mean over runs:

| Model | All (92) | Clear factual (32) | Clear factual, corrected word in the evidence (24) | Language form, declared family (16) | Other, weak or arguable (35) |
|---|---|---|---|---|---|
| four_row (3 seeds) | 0.61 | 0.70 | 0.76 | 0.62 | 0.54 |
| clean_cj (3 seeds) | 0.63 | 0.72 | 0.78 | 0.62 | 0.54 |
| nli_start (1 seed) | 0.64 | 0.78 | 0.86 | 0.64 | 0.53 |
| two_row (3 seeds) | 0.62 | 0.69 | 0.74 | 0.66 | 0.53 |
| fam_generic (2 seeds) | 0.55 | 0.60 | 0.64 | 0.51 | 0.50 |
| Qwen3-8B, zero-shot | 0.62 | 0.72 | 0.76 | 0.59 | 0.58 |

The signal is in the clear factual errors; the 35 weak or arguable errors are near chance for every model. Intervals are
wide (32 pairs: about +/-0.10). A split by the family that the LLM judges recorded shows no such difference (errors with a
family 0.61-0.64, without 0.65-0.67), so the result depends on this reading. Rank-averaging with Qwen3-8B adds at most 0.03.

## What is in the paper

Working copy v34 (not the repo's LaTeX) uses sections 3, 4 and 6 and the intervals. Sections 1, 2 and 5 wait for the
three server seeds of `nli_start` and its two-row twin.
